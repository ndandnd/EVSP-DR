"""R3 of the outside review, verified (not changed) on the curve2 solver: the GIRO-window copies are tried and admitted
even when the reoptimized (moved) matched seeds already fit the plugs, i.e. the early return named by R3
(girowin seed_joint_start.py:277-278, 'matched_seeds_already_jointly_feasible') no longer skips them.
The review's exact reproduction (reviewer_audit/seeds/reproduce_seed_findings.py case 1): one moved seed charging at
minute 10, a feasible GIRO-window copy at minute 20.  Network-free (mock pricer); no Gurobi.
Usage: python -B test_r3_giro_copies.py SOLVER_TREE   (FAIL on solver_src_girowin_20261210, PASS on curve2)"""
import ast
import inspect
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check  # noqa: E402

TREE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TREE))
import seed_joint_start as SJ  # noqa: E402
from capacity_event_pricer import record_occupancy  # noqa: E402
from config import BUS_COST_KX  # noqa: E402

assert Path(SJ.__file__).resolve().parent == TREE, SJ.__file__
check = Check(f'R3 GIRO-window copies on {TREE.name}')
PLUGS = {'2190L': 1, 'PARX': None}


def record(start, end, cost, terminal, trip=0):
    stops = dict(stations=['2190L_0'], cst=[start], cet=[end], kwh=[4 * (end - start)])
    return dict(trips=[trip], charging_stops=stops, expanded_grid_charging_stops=stops,
                cost=BUS_COST_KX + cost, continuous_realized_cost=BUS_COST_KX + cost, terminal_energy_kwh=terminal)


class Net:
    problem = SimpleNamespace(trips=[0])  # the review's mock: realize_blocked reads net.problem.trips

    def __init__(self, candidates):
        self.candidates, self.calls = candidates, 0

    def capacity_terminal_batch(self, duals, surcharge, **kwargs):
        self.calls += 1
        best = min(self.candidates, key=lambda r: r['cost'] + sum(
            surcharge.get(k, 0) * n for k, n in record_occupancy(r).items()))
        return [dict(record=json.loads(json.dumps(best)))]


base = record(10, 11, 1, 10)           # the moved matched seed: fits the plugs on its own
window = record(20, 21, 2, 10)         # GIRO's own minute: the unmoved copy
source = SJ.source_windows([dict(trips=[0], source_charging_stops=window['charging_stops'])], PLUGS)
net = Net([base, window])
placed = []
optional = {'giro_placed': placed} if hasattr(SJ, 'admit_giro_copies') else {}
found, rep = SJ.joint_seed_start(net, [base], giro_windows=source, target=0, occupancy=record_occupancy,
                                 audit=lambda r: r, plugs=PLUGS, trips=[0], partition=True, fleet_cap=1, seconds=1,
                                 **optional)
check('no error in the joint search', 'error' not in rep, str(rep.get('error'))[-300:])
check('matched seeds already fit (the R3 early-return condition holds)',
      rep.get('plug_conflicts_among_matched_seeds') == 0, rep.get('plug_conflicts_among_matched_seeds'))
check('giro_windows attempted despite that (pricing calls > 0)', net.calls > 0, net.calls)
g = rep.get('giro_windows') or {}
check('giro_windows placed the copy', g.get('placed') == 1, g)
check('placed copy charges in its GIRO minute 20 (handed out for admission)',
      [r['charging_stops']['cst'] for _j, r in placed] == [[20]], placed)
added = []
counts = SJ.admit_giro_copies(placed, lambda r: added.append(r) or True, rep) if hasattr(SJ, 'admit_giro_copies') else {}
check('admit_giro_copies admits it through add() and records the counts',
      [r['charging_stops']['cst'] for r in added] == [[20]] and counts.get('admitted') == 1 and
      (rep.get('giro_windows') or {}).get('admission', {}).get('new_columns') == 1, (counts, rep.get('giro_windows')))
check('the joint start is still returned (GIRO-timed set passes the joint check)',
      found is not None and rep.get('found') is True, (rep.get('method'), rep.get('found')))

# production wiring: run_capacity_terminal_cg admits giro_placed before (independently of) the 'if found' branch
src = (TREE / 'run_capacity_terminal_cg.py').read_text()
tree = ast.parse(src)
order = []
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'admit_giro_copies':
        order.append(('admit', node.lineno))
    if isinstance(node, ast.If) and ast.unparse(node.test) == 'found':
        order.append(('if_found', node.lineno))
admit = [ln for k, ln in order if k == 'admit']
found_if = [ln for k, ln in order if k == 'if_found']
check('production: admit_giro_copies is called before and outside "if found:"',
      bool(admit) and bool(found_if) and min(admit) < min(found_if), order)
check('production: joint_seed_start receives giro_placed', 'giro_placed=giro_placed' in src)

# A later missing duty must not discard a successfully placed earlier copy.
partial = []
kwargs = {'placed_out': partial} if 'placed_out' in inspect.signature(SJ.giro_window_records).parameters else {}
whole, diagnostic = SJ.giro_window_records(Net([window]), [(0,), (1,)], source['windows'],
    occupancy=record_occupancy, audit=lambda r: r, plugs=PLUGS, deadline=time.monotonic()+5, **kwargs)
check('incomplete window set is not claimed as a joint incumbent', whole is None and not diagnostic['all_placed'])
check('partial success survives a later missing duty', len(partial) == 1 and partial[0][1]['trips'] == [0], partial)
partial_added = []
partial_report = {'giro_windows': diagnostic}
if hasattr(SJ, 'admit_giro_copies'):
    SJ.admit_giro_copies(partial, lambda r: partial_added.append(r) or True, partial_report)
check('partial successful copy is independently admitted', len(partial_added) == 1, partial_report)

sys.exit(check.finish())
