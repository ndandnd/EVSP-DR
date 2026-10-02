"""Dual stabilization and partial pricing for the capacity-terminal column generation.

Master (minimisation, Gurobi row duals ``Pi``)::

    min  sum_r c_r x_r
    s.t. sum_r a_tr x_r            >= 1          trip t            dual alpha_t >= 0
         sum_r e_r  x_r            >= E          return energy     dual beta    >= 0
         sum_r      x_r            <= K          fleet             dual gamma   <= 0
         sum_r occ_rk x_r          <= P_k        plug row k        Pi_k <= 0, lambda_k = -Pi_k >= 0
         x >= 0

A dual point is the tuple ``(trips: {t: alpha_t}, beta, gamma, lam: {(station, minute): lambda_k})``;
plug rows that are not generated (or carry zero dual) are absent from ``lam``.  The reduced cost of
route ``z`` is ``rc(z) = c_z - sum_{t in z} alpha_t - beta e_z - gamma + sum_k lambda_k occ_zk``.

Lagrangian bound (valid for the full capacity LP for every sign-feasible point, because
``sum_r x_r <= K`` and every route is priced exactly)::

    L(pi) = sum_t alpha_t + beta E + gamma K - sum_k lambda_k P_k + K * min(0, min_z rc(z))

Its Lagrangian subproblem solution is ``x = K e_{z*}`` when ``rc(z*) < 0`` and ``x = 0`` otherwise,
so a supergradient of the concave function ``L`` at ``pi`` (Pessoa et al. 2018, Obs. 1(iii.c),
``g = a - A z``) is, in the coordinates above::

    rc(z*) <  0:  g_t = 1 - K [t in z*],  g_beta = E - K e_z*,  g_gamma = K - K = 0,  g_k = K occ_z*k - P_k
    rc(z*) >= 0:  g_t = 1,                g_beta = E,           g_gamma = K,          g_k = -P_k

(``g_gamma``: d/dgamma [gamma K + K (c - ... - gamma)] = 0;  ``g_k``: d/dlambda_k [-lambda_k P_k +
K lambda_k occ_k] = K occ_k - P_k.)

Modes of :class:`Stabilizer`:

* numeric ``alpha`` (``0`` = off): the legacy fixed-alpha Wentges smoothing of
  ``run_capacity_terminal_cg`` moved here verbatim (one smoothed pass, exact fallback on mispricing).
* ``'auto'``: Pessoa, Sadykov, Uchoa & Vanderbeck (IJOC 2018) self-adjusting Wentges smoothing:
  alpha_0 = 0.5, mis-pricing schedule alpha~_k = [1 - k (1 - alpha_t)]^+ (Table 1 left), alpha update
  from the sign of g_sep . (pi_out - pi_in) (Section 4, f_incr / f_decr), optional directional
  smoothing with beta = cos(gamma) (Table 2, Section 5).

Exactness: every smoothed pass is only used to *find* columns; columns are filtered by their true
reduced cost, and the CG may only stop on a pass that priced the true LP duals (``exact`` flag).
"""
import math
import time

ALPHA0_AUTO = 0.5  # Pessoa et al. 2018 (v4 preprint, experiments): auto-adaptive schedule starts at alpha_0 = 0.5


# ---------------------------------------------------------------------------------- CLI helpers
def parse_smoothing(value):
    """``--smoothing``: ``auto`` or a fixed Wentges alpha in [0, 1)."""
    if isinstance(value, str) and value.strip().lower() == 'auto':
        return 'auto'
    alpha = float(value)
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f'smoothing alpha must be in [0, 1) or "auto", got {value!r}')
    return alpha


def resolve_partial_pricing(value, plugs):
    """``--partial-pricing``: None/0 = off; ``auto`` = minimum finite plug count; else a positive int."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == 'auto':
        finite = [int(p) for p in plugs.values() if p is not None]
        return max(1, min(finite)) if finite else None
    n = int(value)
    if n < 0:
        raise ValueError('partial pricing column limit must be >= 0')
    return n or None


def add_columns(batch, add, rc_eps, limit=None):
    """Add the negative columns of a (rc-sorted) batch; with ``limit`` stop after that many NEW columns.

    ``limit=None`` reproduces ``sum(add(r) for r in batch if r.rc < -eps)`` exactly.  With a limit,
    duplicates (``add`` returns False) do not count, so the caller's duplicate/tolerance handling
    still sees ``0`` only when no new column exists in the whole batch.
    """
    if limit is None:
        return sum(add(item['record']) for item in batch if item['rc'] < -rc_eps)
    added = 0
    for item in batch:
        if item['rc'] < -rc_eps and add(item['record']):
            added += 1
            if added >= limit:
                break
    return added


# ---------------------------------------------------------------------------------- dual algebra
def _plug_keys(*points):
    keys = set()
    for p in points:
        if p is not None:
            keys |= set(p[3])
    return keys


def dot(u, v):
    """Inner product of two dual-shaped tuples (missing keys = 0)."""
    s = sum(u[0].get(t, 0.0) * x for t, x in v[0].items())
    s += u[1] * v[1] + u[2] * v[2]
    s += sum(u[3].get(k, 0.0) * x for k, x in v[3].items())
    return s


def norm(u):
    return math.sqrt(max(0.0, dot(u, u)))


def diff(a, b):
    """a - b."""
    trips = {t: a[0].get(t, 0.0) - b[0].get(t, 0.0) for t in set(a[0]) | set(b[0])}
    lam = {k: a[3].get(k, 0.0) - b[3].get(k, 0.0) for k in _plug_keys(a, b)}
    return trips, a[1] - b[1], a[2] - b[2], lam


def axpy(base, step, direction):
    """base + step * direction."""
    trips = {t: base[0].get(t, 0.0) + step * direction[0].get(t, 0.0) for t in set(base[0]) | set(direction[0])}
    lam = {k: base[3].get(k, 0.0) + step * direction[3].get(k, 0.0) for k in _plug_keys(base, direction)}
    return trips, base[1] + step * direction[1], base[2] + step * direction[2], lam


def project(point, trips):
    """Projection onto the sign-feasible dual orthant: alpha, beta, lambda >= 0, gamma <= 0."""
    return ({t: max(0.0, point[0].get(t, 0.0)) for t in trips}, max(0.0, point[1]), min(0.0, point[2]),
            {k: v for k, v in point[3].items() if v > 1e-12})


def misprice_alpha(alpha, k):
    """Pessoa et al. Table 1 (left): alpha~ = [1 - k (1 - alpha)]^+ for the k-th pricing of a sequence."""
    value = 1.0 - k * (1.0 - alpha)
    return value if value > 1e-9 else 0.0  # k = ceil(1 / (1 - alpha)) must land exactly on 0 (float noise)


def f_incr(alpha):
    """Pessoa et al. Section 4: add ten percent of the amount missing to reach one."""
    return alpha + (1.0 - alpha) * 0.1


def f_decr(alpha):
    """Pessoa et al. Section 4: remove 0.1 (floored at zero)."""
    return max(0.0, alpha - 0.1)


def alpha_update(alpha, g_sep, pi_in, pi_out):
    """Self-adjusting alpha (Pessoa et al. Section 4 text, Figure 4 left).

    The ascent direction g_sep at the separation point makes an angle < 90 degrees with
    (pi_out - pi_in) iff a larger step from pi_in would further increase L, i.e. alpha is too large:
    decrease it.  Otherwise increase it.  (The preprint's Table 1 right, Step 4, prints the
    opposite assignment; the text, Figure 4 and the mis-pricing argument below fix the sign:
    in a mis-pricing the sep column z satisfies l_z(pi_out) >= eta_out >= L(pi_sep) = l_z(pi_sep),
    hence g_sep . (pi_out - pi_sep) >= 0 and the rule must then *decrease* alpha.)
    Returns ``(new_alpha, inner_product)``; alpha is unchanged when pi_out == pi_in.
    """
    direction = diff(pi_out, pi_in)
    if norm(direction) <= 0.0:
        return alpha, 0.0
    inner = dot(g_sep, direction)
    return (f_decr(alpha) if inner > 0 else f_incr(alpha)), inner


# ---------------------------------------------------------------------------------- stabilizer
class Stabilizer:
    """Wentges smoothing state shared by every ``cg_loop`` call of one ``run`` (stability centre,
    best Lagrangian bound, current alpha).  ``price`` is called once per CG iteration."""

    def __init__(self, *, trips, target, fleet_cap, plugs, directional=False, alpha0=ALPHA0_AUTO, occupancy=None):
        from capacity_event_pricer import record_occupancy
        # column -> {(station, minute): count}; relaxed networks (optimistic bound) pass their own rule
        self.occupancy = occupancy or record_occupancy
        self.trips = tuple(trips)
        self.target = target
        self.fleet_cap = fleet_cap
        self.plugs = plugs
        self.directional = bool(directional)
        self.alpha = float(alpha0)
        self.center = None
        self.center_column = None  # record of the min-rc column priced at the centre (None: rc >= 0)
        self.best_bound = -math.inf
        self.force_exact = False

    # -- legacy helpers (verbatim semantics of run_capacity_terminal_cg @ 40c531a1) --
    def mix(self, a, b, alpha):
        trips = {t: alpha * a[0].get(t, 0.0) + (1 - alpha) * b[0].get(t, 0.0) for t in self.trips}
        plugsd = {k: alpha * a[3].get(k, 0.0) + (1 - alpha) * b[3].get(k, 0.0) for k in set(a[3]) | set(b[3])}
        return (trips, alpha * a[1] + (1 - alpha) * b[1], alpha * a[2] + (1 - alpha) * b[2],
                {k: v for k, v in plugsd.items() if v > 1e-12})

    def lagrangian(self, point, min_rc):
        # dual objective of the current master (rows not yet generated have dual 0) + K * min rc
        value = (sum(point[0].values()) + point[1] * self.target + point[2] * self.fleet_cap
                 - sum(lam * self.plugs[k[0]] for k, lam in point[3].items()))
        return value + self.fleet_cap * min(0.0, min_rc)

    def true_rc(self, record, point):
        occ = self.occupancy(record)
        return (record['cost'] - sum(point[0].get(t, 0.0) for t in record['trips'])
                - point[1] * record['terminal_energy_kwh'] - point[2]
                + sum(point[3].get(k, 0.0) * c for k, c in occ.items()))

    # -- subgradient --
    def subgradient(self, column, plug_keys):
        """Supergradient of L at a point whose exact min-rc column is ``column`` (None: rc >= 0),
        restricted to the generated plug rows ``plug_keys`` (the current master's dual space)."""
        K = self.fleet_cap
        lam = {k: -float(self.plugs[k[0]]) for k in plug_keys}
        if column is None:
            return {t: 1.0 for t in self.trips}, float(self.target), float(K), lam
        on = set(column['trips'])
        trips = {t: 1.0 - K * (t in on) for t in self.trips}
        for k, c in self.occupancy(column).items():
            if k in lam:
                lam[k] += K * c
        return trips, float(self.target) - K * column['terminal_energy_kwh'], 0.0, lam

    def directional_point(self, pi_in, pi_out, alpha, plug_keys):
        """Pessoa et al. Table 2 (directional smoothing, beta = cos gamma); falls back to Wentges
        when the centre has no ascent information or the angle is >= 90 degrees."""
        smooth = self.mix(pi_in, pi_out, alpha)
        d = diff(pi_out, pi_in)
        dn = norm(d)
        g = self.subgradient(self.center_column, plug_keys)
        gn = norm(g)
        if dn <= 0.0 or gn <= 0.0:
            return smooth, 0.0
        beta = dot(g, d) / (gn * dn)
        if beta <= 0.0:
            return smooth, 0.0
        pi_g = axpy(pi_in, dn / gn, g)                                   # Step 2
        rho = axpy(pi_out, beta, diff(pi_g, pi_out))                     # Step 3: beta pi_g + (1-beta) pi_out
        r = diff(rho, pi_in)
        rn = norm(r)
        if rn <= 0.0:
            return smooth, 0.0
        step = norm(diff(smooth, pi_in)) / rn                            # Step 4
        return project(axpy(pi_in, step, r), self.trips), beta

    # -- pricing --
    def price(self, true, price_at, mode, rc_eps, plug_keys=(), deadline=None):
        """One CG pricing step.  Returns ``(batch, info, exact)``.

        ``batch``: items whose ``rc`` is the TRUE reduced cost, sorted ascending (an exact pass may
        return a single non-negative item, like the pricer).  ``info``: keys merged into the
        iteration history.  ``exact``: the last pricing call used the true LP duals ``true``.
        ``deadline`` (``time.monotonic()`` value, ``auto`` only): once passed, a mis-pricing
        sequence jumps straight to its true-dual pass instead of walking the alpha~ schedule.
        """
        if mode == 'auto':
            return self._price_auto(true, price_at, rc_eps, plug_keys, deadline)
        return self._price_fixed(true, price_at, mode, rc_eps)

    def _price_fixed(self, true, price_at, smoothing, rc_eps):
        mispriced = False
        exact = False
        if smoothing > 0 and self.center is not None and not self.force_exact:
            point = self.mix(self.center, true, smoothing)
            batch = price_at(point)
            bound = self.lagrangian(point, batch[0]['rc'] if batch else 0.0)
            if bound > self.best_bound:
                self.best_bound, self.center = bound, point
            for item in batch:
                item['rc'] = self.true_rc(item['record'], true)
            batch = sorted((item for item in batch if item['rc'] < -rc_eps), key=lambda x: x['rc'])
            mispriced = not batch
        if smoothing == 0 or self.center is None or mispriced or self.force_exact:
            batch = price_at(true)
            exact = True
            bound = self.lagrangian(true, batch[0]['rc'] if batch else 0.0)
            if bound > self.best_bound or self.center is None:
                self.best_bound, self.center = max(bound, self.best_bound), true
        self.force_exact = False
        return batch, dict(smoothing_mispriced=mispriced, lagrangian_bound=self.best_bound), exact

    def _price_auto(self, true, price_at, rc_eps, plug_keys, deadline=None):
        def evaluate(point):
            batch = price_at(point)
            min_rc = batch[0]['rc'] if batch else 0.0
            bound = self.lagrangian(point, min_rc)
            column = batch[0]['record'] if batch and min_rc < 0 else None
            return batch, bound, column

        info = dict(smoothing_mispriced=False, lagrangian_bound=None, smoothing_alpha=self.alpha,
                    smoothing_passes=0, smoothing_exact_pass=False)
        if self.center is None or self.force_exact:
            batch, bound, column = evaluate(true)
            if self.center is None or bound > self.best_bound:
                self.best_bound, self.center, self.center_column = max(bound, self.best_bound), true, column
            self.force_exact = False
            info.update(lagrangian_bound=self.best_bound, smoothing_passes=1, smoothing_exact_pass=True,
                        smoothing_alpha_next=self.alpha)
            return batch, info, True

        pi_in, alpha_t = self.center, self.alpha
        first_column, first_point, beta_dir, k = None, None, 0.0, 1
        improved = None  # (bound, point, column) of the best point priced in this sequence
        while True:
            a = alpha_t if k == 1 else misprice_alpha(alpha_t, k)
            if k > 1 and a > 0.0 and deadline is not None and time.monotonic() >= deadline:
                # CG time is up: a long alpha~ walk (ceil(1/(1-alpha_t)) calls) would overrun the
                # budget, so end the sequence on the true duals (keeps the exact-pass guarantee).
                a = 0.0
                info['smoothing_deadline_exact'] = True
            exact = a <= 0.0
            if exact:
                point = true
            elif k == 1 and self.directional:
                point, beta_dir = self.directional_point(pi_in, true, a, plug_keys)
            else:                                   # directional switched off inside a mis-pricing sequence
                point = self.mix(pi_in, true, a)
            batch, bound, column = evaluate(point)
            if k == 1:
                first_column, first_point = column, point
            if bound > self.best_bound and (improved is None or bound > improved[0]):
                improved = (bound, point, column)
            if exact:
                break
            for item in batch:
                item['rc'] = self.true_rc(item['record'], true)
            batch = sorted((item for item in batch if item['rc'] < -rc_eps), key=lambda x: x['rc'])
            if batch:
                break
            info['smoothing_mispriced'] = True
            k += 1
        if improved is not None:                    # Wentges: the in-point is the incumbent dual solution
            self.best_bound, self.center, self.center_column = improved
        # alpha_{t+1} from the sub-gradient at the alpha_t separation point (Table 1 right, Steps 3-4)
        g_sep = self.subgradient(first_column, plug_keys)
        self.alpha, inner = alpha_update(alpha_t, g_sep, pi_in, true)
        info.update(lagrangian_bound=self.best_bound, smoothing_passes=k, smoothing_exact_pass=exact,
                    smoothing_alpha_next=self.alpha, smoothing_subgradient_inner=inner,
                    smoothing_first_point_exact=first_point is true)
        if self.directional:
            info['directional_beta'] = beta_dir
        return batch, info, exact
