"""Compact arc-flow (network-flow) LP/MIP over the exact capacity pricing graph of run_capacity_terminal_cg.

The network is the one run_capacity_terminal_cg.main() builds for the same argv (CapacityTerminalNetwork,
identical constructor arguments).  The master rows of the CG are expressed over arcs of the UNPACKED
pricing graph that capacity_terminal_batch searches exactly:

  * a packed arc without capacitated alternatives      -> one arc (its packed cost, no plug use);
  * a packed arc with capacitated alternatives (unit)  -> one capacity-free arc at u_floor (if finite)
                                                          plus one arc per capacitated alternative whose
                                                          base cost is strictly below u_floor (the others
                                                          are dominated: same head, no lower cost, more plug use);
  * sink                                               -> every terminal option (cost, return energy) and every
                                                          retained capacitated terminal alternative (t_*);
  * window start of a capacitated charge                -> per window key: start at a non-integer arrival (integer
                                                          e_k, its own occupancy pattern) or an integer start
                                                          t in [ceil(arrival), floor(latest - duration)] with
                                                          pattern [t, t + L - 1].  Integer starts are shared slots
                                                          per class (station, L) with cumulative counts W; keys are
                                                          matched to slots by Hall's interval condition (exact for
                                                          convex bipartite b-matching), written with 2-D prefix
                                                          sums S.  Exact for station-constant tariffs (checked).

Rows: flow conservation at trip nodes, trip cover >= 1 (inflow to the trip's SOC nodes), aggregate terminal
energy >= target (sink arcs), fleet <= cap (source arcs), key/Hall/slot rows, and plug rows
occupancy(station, minute) <= plugs under the conservative 1-minute rule.  The objective is record['cost']
(BUS_COST_KX on source arcs, start fee + energy on charges).  Integer stage as in the solver: stage 1 minimises
buses, stage 2 caps buses at the stage-1 value and minimises cost - BUS_COST_KX.

Selected integer flows are decomposed into routes (path decomposition + earliest-deadline-first slot
assignment), each rebuilt as the solver does (_record + audit_energy), and written in the solver's
selected_routes.json / summary.json format for validate_selection.py.
"""
import argparse
import json
import math
import os
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import config
# Start fee must be set before pricing/replay modules import it (same rule as run_capacity_terminal_cg).
FEE = float(sys.argv[sys.argv.index('--start-fee') + 1]) if '--start-fee' in sys.argv else 0.0
config.CHARGE_START_COST = FEE

from audit_giro_known_columns import build_problem, HORIZON_MIN, STATIONS  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork, record_occupancy, H  # noqa: E402
from config import BUS_COST_KX, CHARGING_STATIONS  # noqa: E402
from event_pricer_network import TOL, _best_charge_window  # noqa: E402
from station_power import StationPower, parse_station_kw  # noqa: E402
from utils_v2 import load_station_hourly_prices, base_station_name  # noqa: E402
import capacity_event_pricer  # noqa: E402
import event_pricer_network  # noqa: E402
import expanded_path_realization  # noqa: E402
from run_terminal_energy_cg import audit_energy, save, sha  # noqa: E402

# run_terminal_energy_cg resets config.CHARGE_START_COST to 0 when imported; restore the requested fee.
config.CHARGE_START_COST = FEE

# Copied from run_capacity_terminal_cg (not imported: that module pulls in dive_strategies).
DEFAULT_PLUGS = {'2190L': 1, '4808': 1, '7880C': 1, 'JON_A': 1, '3127L': 2, 'PARX': None}

KIND_PACKED, KIND_FLOOR, KIND_ALT, KIND_TFREE, KIND_TCAP = 0, 1, 2, 3, 4


def problem_kwargs(max_trip2trip_min=None):
    kwargs = dict(max_station_to_trip_wait_min=HORIZON_MIN)
    if max_trip2trip_min is not None:
        kwargs['max_trip2trip_min'] = float(max_trip2trip_min)
    return kwargs


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def log(msg, t0=[time.monotonic()]):
    print(f'[{time.monotonic() - t0[0]:9.1f}s rss={peak_rss_gb():6.2f}G] {msg}', flush=True)


# ---------------------------------------------------------------------------------------------- network
def build_network(args):
    """Exactly run_capacity_terminal_cg.main()'s problem/prices/network construction."""
    data = Path(args.data_dir)
    problem = build_problem(data, args.csv, **problem_kwargs(args.max_trip2trip_min))
    prices = load_station_hourly_prices(Path(args.prices), CHARGING_STATIONS)
    plugs = json.loads(args.plugs)
    captured = {m.__name__: m.CHARGE_START_COST
                for m in (capacity_event_pricer, event_pricer_network, expanded_path_realization)}
    if any(v != args.start_fee for v in captured.values()) or config.CHARGE_START_COST != args.start_fee:
        raise RuntimeError(f'start fee {args.start_fee} not applied consistently: {captured}')
    power = StationPower(args.charge_kw, parse_station_kw(args.station_kw))
    two_grid = {} if args.soc_node_step is None else dict(soc_node_step=args.soc_node_step)
    tick = time.monotonic()
    net = CapacityTerminalNetwork(problem, prices, plugs=plugs, soc_step=args.soc_step, block_min=5,
                                  g_kwh=args.battery_kwh, charge_kw=args.charge_kw, reserve_kwh=args.reserve_kwh,
                                  strict_tariff_coverage=not args.non_strict_tariff, station_kw=power.overrides,
                                  **two_grid)
    graph_seconds = time.monotonic() - tick
    identity = dict(capacity_alternatives=int(net.n_alternatives), capacity_window_keys=int(len(net.key_arrival)),
                    capacity_terminal_alternatives=int(len(net.t_src)), packed_arcs=int(net.n_arcs),
                    graph_nodes=len(net.node_meta), node_levels=len(net.grid))
    return net, problem, plugs, power, graph_seconds, identity


# ---------------------------------------------------------------------------------------------- arcs
def extract_arcs(net):
    """Unpacked arc table (numpy arrays) and the terminal-option action list."""
    SINK = net.SINK
    targets = net._arc_targets_np.astype(np.int64)
    costs = np.asarray(net._arc_costs_np, dtype=np.float64)
    n_packed = len(targets)
    src = np.empty(n_packed, dtype=np.int64)
    for node, (s, e) in enumerate(net._arc_slices):
        src[s:e] = node
    is_unit = np.zeros(n_packed, dtype=bool)
    is_unit[net.u_arc] = True
    if np.any(targets[net.u_arc] == SINK):
        raise RuntimeError('unit on a packed sink arc (unexpected)')
    parts = []

    def part(tail, head, cost, energy, kind, ref, key):
        n = len(tail)
        parts.append(dict(tail=np.asarray(tail, np.int64), head=np.asarray(head, np.int64),
                          cost=np.asarray(cost, np.float64),
                          energy=np.broadcast_to(np.asarray(energy, np.float64), (n,)).copy(),
                          kind=np.full(n, kind, np.int8), ref=np.asarray(ref, np.int64),
                          key=np.broadcast_to(np.asarray(key, np.int64), (n,)).copy()))

    plain = np.flatnonzero(~is_unit & (targets != SINK))
    part(src[plain], targets[plain], costs[plain], 0.0, KIND_PACKED, plain, -1)
    units = np.flatnonzero(np.isfinite(net.u_floor))
    ua = net.u_arc[units]
    part(src[ua], targets[ua], net.u_floor[units], 0.0, KIND_FLOOR, units, -1)
    a_floor = net.u_floor[net.a_unit]
    alts = np.flatnonzero(net.a_base < a_floor)  # >= floor: dominated by the capacity-free arc
    aa = net.u_arc[net.a_unit[alts]]
    part(src[aa], targets[aa], net.a_base[alts], 0.0, KIND_ALT, alts, net.a_key[alts].astype(np.int64))
    tf_actions, tf_tail, tf_cost, tf_energy = [], [], [], []
    for source, options in sorted(net.terminal_options.items()):
        for cost, energy, action in options:
            tf_tail.append(source); tf_cost.append(cost); tf_energy.append(energy); tf_actions.append(action)
    part(tf_tail, np.full(len(tf_tail), SINK), tf_cost, np.asarray(tf_energy), KIND_TFREE,
         np.arange(len(tf_tail)), -1)
    nt = len(net.t_src)
    part(net.t_src, np.full(nt, SINK), net.t_base, net.t_energy, KIND_TCAP, np.arange(nt),
         net.t_key.astype(np.int64))
    arcs = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    stats = dict(packed_plain_arcs=int(len(plain)), unit_floor_arcs=int(len(units)),
                 units=int(len(net.u_arc)), units_without_free_floor=int(len(net.u_arc) - len(units)),
                 capacitated_alternatives_kept=int(len(alts)),
                 capacitated_alternatives_dominated=int(net.n_alternatives - len(alts)),
                 packed_sink_arcs_replaced=int(np.sum(~is_unit & (targets == SINK))),
                 terminal_free_options=int(len(tf_tail)), terminal_capacitated_alternatives=int(nt))
    return arcs, tf_actions, stats


def prune(net, arcs):
    """Keep arcs on some source-sink path (forward reach from source, backward reach to sink)."""
    N = len(net.node_meta)
    order = np.argsort(arcs['tail'], kind='stable')
    tails = arcs['tail'][order]
    heads = arcs['head'][order]
    bounds = np.searchsorted(tails, np.arange(N + 1))
    reach = np.zeros(N, bool)
    reach[0] = True
    for node in net.topo:
        if reach[node]:
            reach[heads[bounds[node]:bounds[node + 1]]] = True
    co = np.zeros(N, bool)
    co[net.SINK] = True
    for node in reversed(net.topo):
        if node != net.SINK and bounds[node + 1] > bounds[node]:
            co[node] = bool(co[heads[bounds[node]:bounds[node + 1]]].any())
    keep = reach[arcs['tail']] & co[arcs['head']] & reach[arcs['head']] & co[arcs['tail']]
    return {k: v[keep] for k, v in arcs.items()}, dict(reachable_nodes=int((reach & co).sum()),
                                                        arcs_before_prune=int(len(keep)),
                                                        arcs_after_prune=int(keep.sum()))


# ---------------------------------------------------------------------------------------------- windows
def require_flat_capacitated_tariff(net, plugs):
    """The window formulation below is exact for station-constant tariffs only (the chain instances)."""
    for station, count in plugs.items():
        if count is None:
            continue
        values = set(net.prices[base_station_name(station)].values())
        if len(values) != 1:
            raise NotImplementedError(f'time-varying tariff at capacitated station {station}: the shared-slot '
                                      'window formulation needs per-start costs (not implemented)')


def window_keys(net, arcs, plugs):
    """Per used window key: integer start range [a, b], class (station, L), and the start-at-arrival option.

    Under a station-constant tariff every start costs the same, and the conservative occupancy of a start s
    is [floor(s), ceil(s + dur) - 1].  A non-integer start s is dominated by floor(s) when floor(s) >= arrival,
    otherwise by the arrival itself; so the Pareto starts are the integers in [ceil(arrival), floor(hi)]
    (pattern [t, t + L - 1], L = ceil(dur)) plus the arrival when it is not an integer and its pattern is not
    a superset of the pattern of t = ceil(arrival).
    """
    used = np.unique(arcs['key'][arcs['key'] >= 0])
    st = net.key_station[used].astype(np.int64)
    names = list(net.station_names)
    kw = np.array([net.power.kw(net._station_from_key(int(k))) for k in used]) if len(used) else np.zeros(0)
    arr = net.key_arrival[used]
    lat = net.key_latest[used]
    dur = net.key_energy[used] * 60.0 / kw
    hi = lat - dur
    if np.any(hi < arr - TOL):
        raise RuntimeError('window key without a feasible start')
    a = np.ceil(arr - TOL).astype(np.int64)
    b = np.floor(hi + TOL).astype(np.int64)
    L = np.ceil(dur - TOL).astype(np.int64)
    arr_int = np.abs(arr - np.rint(arr)) <= TOL
    ef = np.floor(arr + TOL).astype(np.int64)
    el = np.ceil(arr + dur - TOL).astype(np.int64) - 1
    window = a <= b
    if np.any(~window & arr_int):
        raise RuntimeError('integer arrival without an integer start')
    # start at arrival kept unless dominated by the integer start a (pattern [a, a+L-1] inside [ef, el])
    endpoint = ~arr_int & ~(window & (a + L - 1 <= el))
    for k in used.tolist():
        if plugs.get(net.station_names[int(net.key_station[k])]) is None:
            raise RuntimeError(f'window key {k} at an uncapacitated station')
    return dict(key=used, station=st, arr=arr, hi=hi, dur=dur, a=a, b=b, L=L, window=window, endpoint=endpoint,
                ef=ef, el=el, names=names,
                naive_patterns=int(np.sum(np.where(window, b - a + 1, 0)) + endpoint.sum()))


def build_model(net, arcs, K, plugs, *, fleet_cap, target):
    """Sparse matrix of the arc-flow model with the shared-slot (Hall) window formulation.

    Columns: x (arcs), e (start-at-arrival count per key), W (cumulative integer-slot starts per class
    (station, L) and minute), S (Hall left-hand sides per class grid point), G (aggregated arrival-start
    patterns).  For each class the keys' integer windows [a_k, b_k] are intervals of slots; integer y_k
    (= key flow - e_k) and slot counts w_t admit an assignment of every unit to a slot inside its window iff
    for every interval [p, q] with p a left and q a right endpoint: sum_{a_k >= p, b_k <= q} y_k <=
    sum_{t=p..q} w_t (Hall's condition for convex bipartite b-matching), with equality on the full range.
    S(i, j) = sum_{a_k >= A_i, b_k <= B_j} y_k by the 2-D prefix recursion; W is cumulative so a Hall row
    and a plug-minute occupancy are each two W entries.
    """
    from scipy.sparse import coo_matrix
    rows, cols, vals = [], [], []
    senses, rhs = [], []
    nrow = [0]

    def new_rows(n, sense, value):
        start = nrow[0]
        nrow[0] += n
        senses.append(np.full(n, sense, dtype='<U1'))
        rhs.append(np.broadcast_to(np.asarray(value, np.float64), (n,)).copy())
        return start

    def put(r, c, v):
        r = np.asarray(r, np.int64).ravel()
        rows.append(r)
        cols.append(np.asarray(c, np.int64).ravel())
        vals.append(np.broadcast_to(np.asarray(v, np.float64), r.shape).copy())

    nx = len(arcs['tail'])
    nk = len(K['key'])
    # ---- column layout
    e_keys = np.flatnonzero(K['endpoint'])
    E0 = nx
    e_col = np.full(nk, -1, np.int64)
    e_col[e_keys] = E0 + np.arange(len(e_keys))
    col = E0 + len(e_keys)
    classes = {}
    in_class = np.flatnonzero(K['window'])
    for k in in_class.tolist():
        classes.setdefault((int(K['station'][k]), int(K['L'][k])), []).append(k)
    W_info = []
    for (s, L), ks in sorted(classes.items()):
        ks = np.asarray(ks)
        tmin, tmax = int(K['a'][ks].min()), int(K['b'][ks].max())
        W_info.append(dict(station=s, L=L, keys=ks, tmin=tmin, tmax=tmax, col=col))
        col += tmax - tmin + 1
    W_end = col
    for c in W_info:
        ks = c['keys']
        A = np.unique(K['a'][ks])
        B = np.unique(K['b'][ks])
        valid = A[:, None] <= B[None, :]
        gid = np.full(valid.shape, -1, np.int64)
        gid[valid] = col + np.arange(valid.sum())
        col += int(valid.sum())
        c.update(A=A, B=B, gid=gid)
    S_end = col
    pat = {}
    for k in e_keys.tolist():
        pk = (int(K['station'][k]), int(K['ef'][k]), int(K['el'][k]))
        if pk not in pat:
            pat[pk] = col
            col += 1
    ncol = col
    # ---- flow rows
    trip_nodes = np.unique(np.concatenate([arcs['tail'], arcs['head']]))
    trip_nodes = trip_nodes[(trip_nodes != 0) & (trip_nodes != net.SINK)]
    node_row = np.full(len(net.node_meta), -1, np.int64)
    r = new_rows(len(trip_nodes), '=', 0.0)
    node_row[trip_nodes] = r + np.arange(len(trip_nodes))
    xi = np.arange(nx)
    ht = node_row[arcs['head']] >= 0
    tt = node_row[arcs['tail']] >= 0
    put(node_row[arcs['head'][ht]], xi[ht], 1.0)
    put(node_row[arcs['tail'][tt]], xi[tt], -1.0)
    trip_index = {t: i for i, t in enumerate(net.problem.trips)}
    node_trip = np.full(len(net.node_meta), -1, np.int64)
    for (trip, _level), node in net.trip_node.items():
        node_trip[node] = trip_index[trip]
    r = new_rows(len(net.problem.trips), '>', 1.0)
    put(r + node_trip[arcs['head'][ht]], xi[ht], 1.0)
    r_fleet = new_rows(1, '<', float(fleet_cap))
    src = arcs['tail'] == 0
    put(np.full(src.sum(), r_fleet), xi[src], 1.0)
    r = new_rows(1, '>', float(target))
    sink = arcs['head'] == net.SINK
    put(np.full(sink.sum(), r), xi[sink], arcs['energy'][sink])
    # ---- key rows: e_k <= key flow (window non-empty) or e_k = key flow (arrival start only)
    keyed = np.flatnonzero(arcs['key'] >= 0)
    kpos = np.searchsorted(K['key'], arcs['key'][keyed])
    only = np.flatnonzero(~K['window'])
    both = np.flatnonzero(K['window'] & K['endpoint'])
    key_row = np.full(nk, -1, np.int64)
    r = new_rows(len(only), '=', 0.0)
    key_row[only] = r + np.arange(len(only))
    r = new_rows(len(both), '<', 0.0)
    key_row[both] = r + np.arange(len(both))
    m = key_row[kpos] >= 0
    put(key_row[kpos[m]], keyed[m], -1.0)
    ek = np.flatnonzero(key_row >= 0)
    put(key_row[ek], e_col[ek], 1.0)
    # ---- per class: S recursion, Hall rows, W monotone, total
    group_row = np.full(nk, -1, np.int64)
    hall_rows = 0
    for c in W_info:
        A, B, gid = c['A'], c['B'], c['gid']
        I, J = np.nonzero(gid >= 0)
        g = gid[I, J]
        r = new_rows(len(g), '=', 0.0)
        rr = r + np.arange(len(g))
        rowid = np.full(gid.shape, -1, np.int64)
        rowid[I, J] = rr
        put(rr, g, 1.0)
        nA, nB = gid.shape
        for di, dj, v in ((1, 0, -1.0), (0, -1, -1.0), (1, -1, 1.0)):
            I2, J2 = I + di, J + dj
            ok = (I2 < nA) & (J2 >= 0)
            ok[ok] &= gid[I2[ok], J2[ok]] >= 0
            put(rr[ok], gid[I2[ok], J2[ok]], v)
        ks = c['keys']
        ia = np.searchsorted(A, K['a'][ks])
        jb = np.searchsorted(B, K['b'][ks])
        group_row[ks] = rowid[ia, jb]
        # Hall: S(i, j) - W(B_j) + W(A_i - 1) <= 0
        r = new_rows(len(g), '<', 0.0)
        hr = r + np.arange(len(g))
        hall_rows += len(g)
        put(hr, g, 1.0)
        put(hr, c['col'] + (B[J] - c['tmin']), -1.0)
        prev = A[I] - 1
        ok = prev >= c['tmin']
        put(hr[ok], c['col'] + (prev[ok] - c['tmin']), 1.0)
        # total: S(0, last) = W(tmax)
        r = new_rows(1, '=', 0.0)
        put([r], [gid[0, nB - 1]], 1.0)
        put([r], [c['col'] + c['tmax'] - c['tmin']], -1.0)
        # monotone cumulative counts
        n = c['tmax'] - c['tmin']
        if n:
            r = new_rows(n, '>', 0.0)
            put(r + np.arange(n), c['col'] + 1 + np.arange(n), 1.0)
            put(r + np.arange(n), c['col'] + np.arange(n), -1.0)
    # group terms: - key flow + e_k in the S recursion row of the key's (a, b)
    m = group_row[kpos] >= 0
    put(group_row[kpos[m]], keyed[m], -1.0)
    ek = np.flatnonzero((group_row >= 0) & (e_col >= 0))
    put(group_row[ek], e_col[ek], 1.0)
    # ---- aggregated arrival-start patterns
    r = new_rows(len(pat), '=', 0.0)
    prow = {pk: r + i for i, pk in enumerate(pat)}
    put([prow[pk] for pk in pat], list(pat.values()), 1.0)
    for k in e_keys.tolist():
        pk = (int(K['station'][k]), int(K['ef'][k]), int(K['el'][k]))
        put([prow[pk]], [e_col[k]], -1.0)
    # ---- plug rows (station, minute)
    p_s, p_m, p_c, p_v = [], [], [], []
    for c in W_info:
        L, t0, t1 = c['L'], c['tmin'], c['tmax']
        mins = np.arange(t0, t1 + L)
        p_s.append(np.full(len(mins), c['station'])); p_m.append(mins)
        p_c.append(c['col'] + np.minimum(mins, t1) - t0); p_v.append(np.ones(len(mins)))
        back = mins - L
        ok = (back >= t0) & (back < t1)
        p_s.append(np.full(ok.sum(), c['station'])); p_m.append(mins[ok])
        p_c.append(c['col'] + back[ok] - t0); p_v.append(-np.ones(ok.sum()))
    for (s, f, l), cc in pat.items():
        mins = np.arange(f, l + 1)
        p_s.append(np.full(len(mins), s)); p_m.append(mins)
        p_c.append(np.full(len(mins), cc)); p_v.append(np.ones(len(mins)))
    p_s, p_m = np.concatenate(p_s), np.concatenate(p_m)
    p_c, p_v = np.concatenate(p_c), np.concatenate(p_v)
    code = p_s * (H + 2) + p_m
    upairs, inv = np.unique(code, return_inverse=True)
    cap = np.array([float(plugs[K['names'][s]]) for s in (upairs // (H + 2)).tolist()])
    r = new_rows(len(upairs), '<', cap)
    put(r + inv, p_c, p_v)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(nrow[0], ncol)).tocsr()
    A.eliminate_zeros()
    layout = dict(nx=nx, E0=E0, W0=E0 + len(e_keys), W_end=W_end, S_end=S_end, ncol=ncol, e_col=e_col,
                  W_info=W_info, pat=pat, r_fleet=r_fleet)
    blocks = dict(rows=int(nrow[0]), columns=int(ncol), nonzeros=int(A.nnz), x_columns=nx,
                  e_columns=int(len(e_keys)), W_columns=int(W_end - E0 - len(e_keys)), S_columns=int(S_end - W_end),
                  G_columns=int(len(pat)), classes=len(W_info), hall_rows=int(hall_rows),
                  conservation_rows=int(len(trip_nodes)), cover_rows=len(net.problem.trips),
                  plug_rows=int(len(upairs)), used_window_keys=int(nk),
                  keys_arrival_start_only=int(len(only)), keys_with_arrival_option=int(len(e_keys)),
                  naive_per_key_window_patterns=K['naive_patterns'])
    return A, np.concatenate(senses), np.concatenate(rhs), layout, blocks


# ---------------------------------------------------------------------------------------------- routes
def assign_starts(K, layout, sol):
    """Integer slot counts and key flows -> start times per key (earliest-deadline-first per class)."""
    import heapq
    nk = len(K['key'])
    flow = layout['key_flow']
    e = np.zeros(nk, np.int64)
    has = layout['e_col'] >= 0
    e[has] = np.rint(sol[layout['e_col'][has]]).astype(np.int64)
    starts = {int(K['key'][k]): [float(K['arr'][k])] * int(e[k]) for k in range(nk)}
    for c in layout['W_info']:
        n = c['tmax'] - c['tmin'] + 1
        W = np.rint(sol[c['col']:c['col'] + n]).astype(np.int64)
        w = np.diff(np.concatenate([[0], W]))
        if np.any(w < 0):
            raise RuntimeError('cumulative slot counts decrease')
        ks = sorted(c['keys'].tolist(), key=lambda k: K['a'][k])
        heap, pos = [], 0
        for t in range(c['tmin'], c['tmax'] + 1):
            while pos < len(ks) and K['a'][ks[pos]] <= t:
                k = ks[pos]
                y = int(flow[k] - e[k])
                if y < 0:
                    raise RuntimeError('negative slot demand')
                if y:
                    heapq.heappush(heap, [int(K['b'][k]), k, y])
                pos += 1
            for _ in range(int(w[t - c['tmin']])):
                if not heap:
                    raise RuntimeError('slot without a key (Hall total violated)')
                item = heap[0]
                if item[0] < t:
                    raise RuntimeError('EDF assignment past a deadline (Hall condition violated)')
                k = item[1]
                starts[int(K['key'][k])].append(float(min(max(float(t), K['arr'][k]), max(K['hi'][k], K['arr'][k]))))
                item[2] -= 1
                if not item[2]:
                    heapq.heappop(heap)
        if heap or pos < len(ks) and any(flow[k] - e[k] for k in ks[pos:]):
            raise RuntimeError('key demand left unassigned')
    return starts


def decompose(net, arcs, K, layout, sol, tf_actions, plugs):
    nx = layout['nx']
    xval = sol[:nx]
    flow = np.rint(xval).astype(np.int64)
    if np.max(np.abs(sol - np.rint(sol))[:layout['S_end']]) > 1e-6:
        raise RuntimeError('non-integral solution')
    keyed = arcs['key'] >= 0
    kpos = np.searchsorted(K['key'], arcs['key'][keyed])
    layout['key_flow'] = np.bincount(kpos, weights=flow[keyed], minlength=len(K['key'])).astype(np.int64)
    starts = assign_starts(K, layout, sol)
    used = np.flatnonzero(flow > 0)
    out = defaultdict(list)
    for a in used.tolist():
        out[int(arcs['tail'][a])].append(a)
    remaining = {a: int(flow[a]) for a in used.tolist()}
    paths = []
    while any(remaining[a] for a in out[0]):
        node, path = 0, []
        while node != net.SINK:
            a = next(a for a in out[node] if remaining[a] > 0)
            remaining[a] -= 1
            path.append(a)
            node = int(arcs['head'][a])
        paths.append(path)
    if any(remaining.values()):
        raise RuntimeError('flow left after path decomposition (conservation broken)')
    routes = []
    for path in paths:
        actions, arc_cost = [], 0.0
        for a in path:
            tail, head, kind, ref = int(arcs['tail'][a]), int(arcs['head'][a]), int(arcs['kind'][a]), int(arcs['ref'][a])
            arc_cost += float(arcs['cost'][a])
            if kind == KIND_PACKED:
                actions.append(dict(net._edge_action(tail, head)))
            elif kind == KIND_FLOOR:
                actions.append(free_floor_action(net, tail, head, ref))
            elif kind == KIND_TFREE:
                actions.append(dict(tf_actions[ref]))
            else:
                kid = int(arcs['key'][a])
                start = starts[kid].pop()
                station = net._station_from_key(kid)
                exit_level = int(net.a_exit[ref]) if kind == KIND_ALT else int(net.t_exit[ref])
                if kind == KIND_TCAP and base_station_name(net.t_station[ref]) != base_station_name(station):
                    raise RuntimeError('terminal alternative station mismatch')
                actions.append(net._charge_action(tail, head, station, exit_level, start))
        energy = float(arcs['energy'][path[-1]])
        record = net._record(actions)
        record['terminal_energy_kwh'] = energy
        record = audit_energy(net, record)
        if not record['trips'] or len(set(record['trips'])) != len(record['trips']):
            raise RuntimeError('empty or repeated-trip route')
        if not math.isclose(record['cost'], arc_cost, abs_tol=2e-5, rel_tol=1e-9):
            raise RuntimeError(f'arc-flow cost mismatch: arcs {arc_cost} != record {record["cost"]}')
        occ = {k: v for k, v in record_occupancy(record).items() if plugs.get(k[0]) is not None}
        record['capacity_occupancy'] = sorted([s, mm, c] for (s, mm), c in occ.items())
        record['arcflow_arc_cost'] = arc_cost
        routes.append(record)
    if any(starts.values()):
        raise RuntimeError('window starts left after decomposition')
    return routes


def free_floor_action(net, source, target, unit):
    """The capacity-free winner of a unit (same branch as CapacityTerminalNetwork._action_for)."""
    recipe = int(net.u_recipe[unit])
    if recipe < 0:
        raise RuntimeError('unit without free floor')
    if recipe == 0:
        _kind, trip, _level = net.node_meta[source]
        successor = None if target == net.SINK else net.node_meta[target][1]
        travel, deadhead = (net.trip_depot[trip] if successor is None else net.trip_trip[trip][successor])
        return {'kind': 'direct', 'from_trip': trip, 'next_trip': successor,
                'travel_min': travel, 'deadhead_kwh': deadhead}
    station_index, target_level = divmod(recipe - 1, len(net.grid))
    station = STATIONS[station_index]
    action = net._charge_action(source, target, station, target_level)
    sel = _best_charge_window(station, action['arrival_min'], action['deadline_min'], action['kwh'],
                              event_times=net.events, station_prices=net.prices,
                              charge_kw=net.power.kw(station))
    action['cst'], action['cet'] = sel[1], sel[2]
    return action


# ---------------------------------------------------------------------------------------------- route -> model point
def map_routes(net, arcs, K, layout, routes):
    """Model vector for a list of solver route records (e.g. a CG selected_routes.json).

    Each route is replayed on the SOC node grid (same flooring as _record/realize_expanded_path), every
    transition is matched to an arc of the model (capacitated charges to the alternative with the same window
    key; capacity-free transitions to the free arc between the same nodes), and every capacitated start s is
    mapped to the slot floor(s) (dominating occupancy) or to the arrival option.  Returns (vector, notes).
    """
    from event_pricer_network import _floor_level
    Nn = len(net.node_meta)
    code = arcs['tail'] * Nn + arcs['head']
    order = np.argsort(code, kind='stable')
    scode = code[order]
    x = np.zeros(layout['ncol'])
    notes = []
    slot_use = defaultdict(int)  # (key position, slot or 'e') -> count
    grid = net.grid
    step = net.soc_step

    def candidates(tail, head):
        lo, hi = np.searchsorted(scode, tail * Nn + head), np.searchsorted(scode, tail * Nn + head, side='right')
        return order[lo:hi].tolist()

    for index, route in enumerate(routes):
        trips = list(route['trips'])
        nodes = list(route['route_nodes'])
        stops = route['expanded_grid_charging_stops']
        stop = 0
        travel, deadhead = net.depot_trip[trips[0]]
        level = _floor_level(grid, step, net.g - deadhead)
        node = net.trip_node[(trips[0], level)]
        chosen = [a for a in candidates(0, node) if arcs['kind'][a] == KIND_PACKED]
        if len(chosen) != 1:
            raise RuntimeError(f'route {index}: no source arc')
        path_cost = float(arcs['cost'][chosen[0]])
        x[chosen[0]] += 1
        position = nodes.index(trips[0])
        for i, trip in enumerate(trips):
            successor = trips[i + 1] if i + 1 < len(trips) else None
            nxt = nodes[position + 1]
            soc_exit = grid[level] - net.problem.trip_energy[trip]
            if isinstance(nxt, str) and position + 1 < len(nodes) - 1:
                station = nxt
                if stops['stations'][stop] != station:
                    raise RuntimeError(f'route {index}: stop alignment')
                in_min, in_kwh = net.trip_station[trip][station]
                entry = _floor_level(grid, step, soc_exit - in_kwh)
                exit_level = int(round((grid[entry] + float(stops['kwh'][stop])) / step))
                out_min, out_kwh = (net.station_depot[station] if successor is None
                                    else net.station_trip[station][successor])
                level = _floor_level(grid, step, grid[exit_level] - out_kwh)
                charge = (station, float(stops['cst'][stop]), float(stops['kwh'][stop]), exit_level, in_min, out_min)
                stop += 1
                position += 2
            else:
                travel, dkwh = (net.trip_depot[trip] if successor is None else net.trip_trip[trip][successor])
                level = _floor_level(grid, step, soc_exit - dkwh)
                charge = None
                position += 1
            head = net.SINK if successor is None else net.trip_node[(successor, level)]
            tail = node
            cand = candidates(tail, head)
            pick = None
            if charge is not None and net.plugs.get(base_station_name(charge[0])) is not None:
                station, cst, kwh, exit_level, _i, _o = charge
                for a in cand:
                    if arcs['kind'][a] in (KIND_ALT, KIND_TCAP):
                        kid = int(arcs['key'][a])
                        if (base_station_name(net._station_from_key(kid)) == base_station_name(station)
                                and abs(float(net.key_energy[kid]) - kwh) < 1e-6
                                and (int(net.a_exit[arcs['ref'][a]]) if arcs['kind'][a] == KIND_ALT
                                     else int(net.t_exit[arcs['ref'][a]])) == exit_level):
                            pick = a
                            break
                if pick is None:
                    raise RuntimeError(f'route {index}: no capacitated alternative {charge} {tail}->{head}')
                kp = int(np.searchsorted(K['key'], arcs['key'][pick]))
                t = math.floor(cst + TOL)
                if K['window'][kp] and K['a'][kp] <= t <= K['b'][kp]:
                    slot_use[(kp, t)] += 1
                elif layout['e_col'][kp] >= 0:
                    slot_use[(kp, 'e')] += 1
                else:
                    raise RuntimeError(f'route {index}: start {cst} not representable for key {kp}')
            else:
                free = [a for a in cand if arcs['kind'][a] in (KIND_PACKED, KIND_FLOOR, KIND_TFREE)]
                if head == net.SINK:
                    free = [a for a in free if abs(arcs['energy'][a] - route['terminal_energy_kwh']) < 1e-6]
                if not free:
                    raise RuntimeError(f'route {index}: no free arc {tail}->{head} ({charge})')
                pick = min(free, key=lambda a: arcs['cost'][a])
            x[pick] += 1
            path_cost += float(arcs['cost'][pick])
            node = head
        if not math.isclose(path_cost, route['cost'], abs_tol=2e-5):
            notes.append(dict(route=index, arc_cost=path_cost, record_cost=route['cost']))
    # slot vector: e, W (cumulative), S (prefix sums), G (patterns)
    for (kp, t), n in slot_use.items():
        if t == 'e':
            x[layout['e_col'][kp]] += n
    yk = defaultdict(int)
    for (kp, t), n in slot_use.items():
        if t != 'e':
            yk[kp] += n
    for c in layout['W_info']:
        members = set(c['keys'].tolist())
        w = np.zeros(c['tmax'] - c['tmin'] + 1)
        for (kp, t), n in slot_use.items():
            if t != 'e' and kp in members:
                w[t - c['tmin']] += n
        x[c['col']:c['col'] + len(w)] = np.cumsum(w)
        A, B, gid = c['A'], c['B'], c['gid']
        for k in members & set(yk):
            inside = (A[:, None] <= K['a'][k]) & (B[None, :] >= K['b'][k]) & (gid >= 0)
            x[gid[inside]] += yk[k]
    for (s, f, l), cc in layout['pat'].items():
        x[cc] = sum(x[layout['e_col'][k]] for k in np.flatnonzero(layout['e_col'] >= 0).tolist()
                    if (int(K['station'][k]), int(K['ef'][k]), int(K['el'][k])) == (s, f, l))
    return x, notes


def check_point(A, sense, rhs, v):
    lhs = A @ v
    viol = np.where(sense == '=', np.abs(lhs - rhs), np.where(sense == '<', lhs - rhs, rhs - lhs))
    return float(max(0.0, viol.max())), int(np.sum(viol > 1e-6))


# ---------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data-dir', required=True)
    p.add_argument('--csv', required=True)
    p.add_argument('--prices', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--target', type=float, default=0.0)
    p.add_argument('--fleet-cap', type=int, required=True)
    p.add_argument('--plugs', default=json.dumps(DEFAULT_PLUGS))
    p.add_argument('--soc-step', type=float, required=True)
    p.add_argument('--soc-node-step', type=float, default=None)
    p.add_argument('--charge-kw', type=float, required=True)
    p.add_argument('--station-kw', default=None)
    p.add_argument('--battery-kwh', type=float, default=240.0)
    p.add_argument('--reserve-kwh', type=float, default=0.0)
    p.add_argument('--start-fee', type=float, default=0.0)
    p.add_argument('--non-strict-tariff', action='store_true')
    p.add_argument('--max-trip2trip-min', type=float, default=None)
    p.add_argument('--mode', choices=['stats', 'lp', 'mip', 'check'], required=True)
    p.add_argument('--routes', default=None, help='check: solver route records (selected_routes.json) to map')
    p.add_argument('--mip-start-routes', default=None, help='mip: route records used as the stage-1 MIP start')
    p.add_argument('--lp-start-routes', default=None, help='lp: route records used as simplex primal start (PStart)')
    p.add_argument('--expect-identity', default=None, help='JSON dict of graph identity fields to assert')
    p.add_argument('--lp-method', type=int, default=-1, help='Gurobi Method for --mode lp (default automatic)')
    p.add_argument('--fleet-seconds', type=float, default=3600)
    p.add_argument('--charging-seconds', type=float, default=3600)
    p.add_argument('--nodefile-dir', default=None)
    p.add_argument('--gurobi-param', action='append', default=[],
                   help='NAME=VALUE extra Gurobi parameter (recorded; use only with a stated reason)')
    p.add_argument('--lp-seconds', type=float, default=None, help='TimeLimit for --mode lp')
    p.add_argument('--nodefile-start', type=float, default=None)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    threads = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    report = dict(mode=args.mode, argv=sys.argv, threads=threads, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  host=os.uname().nodename, started_unix=time.time(), module_sha256=sha(__file__))
    if args.mode != 'stats':
        from master_lp_gurobi import gurobi_preflight
        report['gurobi_preflight'] = gurobi_preflight()
    log('building network')
    net, problem, plugs, power, graph_seconds, identity = build_network(args)
    report.update(graph_seconds=graph_seconds, identity=identity)
    log(f'network built {identity}')
    if args.expect_identity:
        expected = json.loads(args.expect_identity)
        bad = {k: (identity.get(k), v) for k, v in expected.items() if identity.get(k) != v}
        if bad:
            report['identity_mismatch'] = bad
            save(out / 'report.json', report)
            raise SystemExit(f'graph identity mismatch: {bad}')
        report['identity_verified'] = expected
    require_flat_capacitated_tariff(net, plugs)
    tick = time.monotonic()
    arcs, tf_actions, arc_stats = extract_arcs(net)
    arcs, prune_stats = prune(net, arcs)
    K = window_keys(net, arcs, plugs)
    # every alternative sharing a window key costs the same at every start (flat tariff): check
    keyed = arcs['key'] >= 0
    kpos = np.searchsorted(K['key'], arcs['key'][keyed])
    names = K['names']
    key_cost = np.array([FEE + net.energy_cost(names[int(K['station'][k])], float(K['arr'][k]), float(K['dur'][k]))
                         for k in range(len(K['key']))])
    worst = float(np.max(np.abs(arcs['cost'][keyed] - key_cost[kpos]))) if keyed.any() else 0.0
    if worst > 1e-7:
        raise RuntimeError(f'alternative base cost differs from its window-key cost by {worst}')
    kinds = {name: int((arcs['kind'] == k).sum()) for name, k in
             (('packed', KIND_PACKED), ('floor', KIND_FLOOR), ('alt', KIND_ALT), ('terminal_free', KIND_TFREE),
              ('terminal_cap', KIND_TCAP))}
    report['arcflow_sizes'] = dict(**arc_stats, **prune_stats, arcs_by_kind_after_prune=kinds,
                                   alt_vs_key_cost_max_abs_diff=worst, extraction_seconds=time.monotonic() - tick)
    log(f"sizes {report['arcflow_sizes']}")
    tick = time.monotonic()
    A, sense, rhs, layout, blocks = build_model(net, arcs, K, plugs, fleet_cap=args.fleet_cap, target=args.target)
    report['model'] = dict(blocks, matrix_seconds=time.monotonic() - tick)
    log(f"model {report['model']}")
    ncol = layout['ncol']
    nx = layout['nx']
    cost = np.zeros(ncol)
    cost[:nx] = arcs['cost']
    report['peak_rss_gb_before_gurobi'] = peak_rss_gb()
    start_vector = None
    if args.mode == 'check' or args.mip_start_routes or args.lp_start_routes:
        path = Path(args.routes if args.mode == 'check' else (args.mip_start_routes or args.lp_start_routes))
        routes = json.loads(path.read_text())
        start_vector, notes = map_routes(net, arcs, K, layout, routes)
        worst, count = check_point(A, sense, rhs, start_vector)
        src = np.zeros(ncol)
        src[:nx] = (arcs['tail'] == 0).astype(float)
        report['route_point'] = dict(path=str(path), sha256=sha(path), routes=len(routes),
                                     objective=float(cost @ start_vector), route_weight=float(src @ start_vector),
                                     max_violation=worst, violated_rows=count, cost_notes=notes,
                                     record_cost_sum=sum(r['cost'] for r in routes))
        log(f"route point {report['route_point']}")
    if args.mode == 'check':
        report['peak_rss_gb'] = peak_rss_gb()
        save(out / 'report.json', report)
        log('done')
        return
    if args.mode == 'stats':
        report['peak_rss_gb'] = peak_rss_gb()
        save(out / 'report.json', report)
        log('done')
        return
    import gurobipy as gp
    m = gp.Model('capacity_arcflow')
    m.Params.Threads = threads
    m.Params.LogFile = str(out / f'{args.mode}.gurobi.log')
    if args.nodefile_dir:
        m.Params.NodefileDir = args.nodefile_dir
    if args.nodefile_start is not None:
        m.Params.NodefileStart = args.nodefile_start
    for item in args.gurobi_param:
        name, _, value = item.partition('=')
        m.setParam(name.strip(), float(value) if any(ch in value for ch in '.eE') else int(value))
    integer = args.mode == 'mip'
    vtype = np.full(ncol, gp.GRB.CONTINUOUS)
    if integer:
        vtype[:layout['W_end']] = gp.GRB.INTEGER  # x, e, W integer
    ub = np.full(ncol, np.inf)
    ub[:layout['W0']] = float(args.fleet_cap)  # x and e: at most fleet_cap buses use one arc / one key
    var = m.addMVar(ncol, lb=0.0, ub=ub, obj=cost, vtype=vtype)
    m.addMConstr(A, var, sense, rhs)
    del A
    m.update()
    report['gurobi_model'] = dict(NumVars=m.NumVars, NumConstrs=m.NumConstrs, NumNZs=m.NumNZs,
                                  NumIntVars=m.NumIntVars, gurobi_version='.'.join(map(str, gp.gurobi.version())))
    log(f"gurobi model built {report['gurobi_model']}")
    src_mask = np.zeros(ncol)
    src_mask[:nx] = (arcs['tail'] == 0).astype(float)
    if args.mode == 'lp':
        m.Params.Method = args.lp_method
        if args.lp_seconds is not None:
            m.Params.TimeLimit = args.lp_seconds
        if start_vector is not None:
            var.PStart = start_vector
        tick = time.monotonic()
        m.optimize()
        sol = var.X if m.Status == gp.GRB.OPTIMAL else None
        report['lp'] = dict(status=m.Status, method=args.lp_method, seconds=time.monotonic() - tick,
                            objective=m.ObjVal if m.SolCount else None, iterations=m.IterCount,
                            barrier_iterations=m.BarIterCount, extra_params=args.gurobi_param)
        for attr in ('ObjVal', 'ObjBound', 'BarObjPrimal', 'BarObjDual'):
            try:
                value = m.getAttr(attr)
                report['lp'][f'attr_{attr}'] = value if math.isfinite(value) else str(value)
            except Exception as exc:  # attribute not available for this status/method
                report['lp'][f'attr_{attr}'] = f'unavailable: {type(exc).__name__}'
        if sol is not None:
            weight = float(src_mask @ sol)
            report['lp'].update(route_weight=weight, nonfleet_objective=m.ObjVal - BUS_COST_KX * weight,
                                fractional_x=int(np.sum(np.abs(sol[:nx] - np.rint(sol[:nx])) > 1e-6)))
        report['peak_rss_gb'] = peak_rss_gb()
        save(out / 'report.json', report)
        log(f"lp {report['lp']}")
        return
    # ---- MIP stage 1: buses (as run_capacity_terminal_cg: MIPGap 0, objective sum of route columns)
    m.Params.MIPGap = 0
    m.setObjective(src_mask @ var)
    m.Params.TimeLimit = args.fleet_seconds
    if start_vector is not None:
        var.Start = start_vector
    m.Params.LogFile = str(out / 'fleet.gurobi.log')
    tick = time.monotonic()
    m.optimize()
    report['fleet_stage'] = dict(status=m.Status, seconds=time.monotonic() - tick,
                                 bound=m.ObjBound if m.Status != gp.GRB.INFEASIBLE else None,
                                 buses=round(m.ObjVal) if m.SolCount else None, nodes=m.NodeCount)
    log(f"fleet {report['fleet_stage']}")
    save(out / 'report.json', report)
    selected = None
    if m.SolCount:
        buses = round(m.ObjVal)
        start = var.X
        m.addConstr(src_mask @ var <= buses, name='stage_one_incumbent_fleet_cap')
        m.setObjective((cost - BUS_COST_KX * src_mask) @ var)
        var.Start = start
        m.Params.TimeLimit = args.charging_seconds
        m.Params.LogFile = str(out / 'charging.gurobi.log')
        tick = time.monotonic()
        m.optimize()
        report['charging_stage_mip'] = dict(status=m.Status, seconds=time.monotonic() - tick,
                                            objective=m.ObjVal if m.SolCount else None, bound=m.ObjBound,
                                            nodes=m.NodeCount)
        log(f"charging {report['charging_stage_mip']}")
        if m.SolCount:
            sol = var.X
            tick = time.monotonic()
            selected = decompose(net, arcs, K, layout, sol, tf_actions, plugs)
            report['decomposition_seconds'] = time.monotonic() - tick
    m.dispose()
    report['peak_rss_gb'] = peak_rss_gb()
    save(out / 'report.json', report)
    # ---- solver-format summary.json / selected_routes.json (fields validate_selection.py reads)
    data = Path(args.data_dir)
    summary = dict(solver='capacity_arcflow (compact arc-flow MIP, no column generation)',
                   terminal_target_kwh=args.target, fleet_cap=args.fleet_cap,
                   fleet_stage=report['fleet_stage'], plugs=plugs, graph_seconds=graph_seconds, **identity,
                   arcflow_sizes=report['arcflow_sizes'], model=report['model'], seed_routes=[],
                   proof_scope='full arc-flow MIP over the unpacked capacity event graph (1-minute conservative '
                               'plug rows, all rows explicit); proof = Gurobi status/bound of each stage')
    if selected:
        load = defaultdict(int)
        for r in selected:
            for s, mm, c in r['capacity_occupancy']:
                load[(s, mm)] += c
        summary['selected_plug_violations'] = {f'{s}:{mm}': v for (s, mm), v in load.items() if v > plugs[s]}
        summary['selected_terminal_kwh'] = sum(r['terminal_energy_kwh'] for r in selected)
        summary['selected_continuous_charging_cost'] = sum(r['continuous_realized_cost'] - BUS_COST_KX
                                                           for r in selected)
        st = report['charging_stage_mip']
        # cost = recomputed record costs (validator compares to 1e-6); the raw MIP objective is kept beside it
        summary['charging_stage'] = dict(status=st['status'], cost=sum(r['cost'] - BUS_COST_KX for r in selected),
                                         mip_objective=st['objective'], bound=st['bound'], fleet=len(selected))
        save(out / 'selected_routes.json', selected)
    summary['input_hashes'] = {str(path): sha(path) for path in
                               [data / args.csv, Path(args.prices), data / 'Ref_dict.csv', data / 'par_ref_dhd.csv']}
    summary['inputs'] = dict(data_dir=str(data), instance=str(data / args.csv), tariff=str(Path(args.prices)))
    summary['physics'] = dict(battery_kwh=args.battery_kwh, initial_kwh=args.battery_kwh, **power.record(),
                              reserve_kwh=args.reserve_kwh, soc_step=args.soc_step, time_step=5, shared_capacity=True,
                              plug_rows='1-minute conservative, all rows (arc-flow)', charge_start_fee=args.start_fee,
                              coverage='cover', non_strict_tariff=bool(args.non_strict_tariff),
                              bus_cost_kx=BUS_COST_KX,
                              max_trip2trip_min=57.0 if args.max_trip2trip_min is None else args.max_trip2trip_min,
                              max_station_to_trip_wait_min=HORIZON_MIN)
    if args.soc_node_step is not None:
        summary['physics']['soc_node_step'] = args.soc_node_step
    summary['selection_state'] = 'selected' if selected else 'no_selection'
    save(out / 'summary.json', summary)
    log('done')
    if not selected:
        sys.exit(3)


if __name__ == '__main__':
    main()
