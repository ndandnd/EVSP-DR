"""The frozen checker itself is the oracle; only its nested function is loaded."""
import ast
import inspect
import os
import textwrap
import math
import random
from collections import defaultdict
from pathlib import Path
import pytest
HERE=Path(__file__).resolve().parent
PATCHED=Path(os.environ.get('CAPACITY_CG_SOURCE',str(HERE.parent/'solver_overlay/run_capacity_terminal_cg.py')))
ORIGINAL=None

def reference():
    out_keys = []
    for k, items in incidence.items():
        if k in cap_rows:
            continue
        load = sum(v.X * c for v, c in items)
        if load > plugs[k[0]] + viol_tol:
            out_keys.append(k)
    return out_keys

def function(path, env):
    if path is None:
        node=ast.parse(textwrap.dedent(inspect.getsource(reference))).body[0]
        node.name='violated'
    else:
        tree=ast.parse(path.read_text())
        run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        node=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='violated')
    code=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    exec(compile(code,str(path),'exec'),env)
    return env['violated']

class Var:
    def __init__(self,x):self.x=x;self.reads=0
    @property
    def X(self):self.reads+=1;return self.x
class Model:
    def __init__(self):self.calls=0
    def getAttr(self,name,variables):
        assert name=='X';self.calls+=1;return [v.x for v in variables]
def pair(xs,incidence,cap_rows=None,plugs=None):
    variables=[Var(x) for x in xs];m=Model()
    inc={k:[(variables[i],c) for i,c in items] for k,items in incidence.items()}
    env=dict(variables=variables,m=m,incidence=inc,cap_rows=cap_rows or {},plugs=plugs or {'A':1,'B':2,'closed':0},viol_tol=1e-6)
    return function(ORIGINAL,dict(env)),function(PATCHED,dict(env)),env

def test_exact_threshold_order_and_counts():
    threshold=1+1e-6
    old,new,e=pair([threshold,math.nextafter(threshold,math.inf),math.nextafter(threshold,-math.inf),.6,-1e-9],{
      ('A',9):[(0,1)],('A',3):[(1,1)],('A',7):[(2,1)],('A',4):[(3,2)],('A',5):[(4,1)],('closed',6):[(3,1)],('B',8):[(3,4)]})
    assert old()==new()==[('A',3),('A',4),('closed',6),('B',8)]
    assert e['m'].calls==1

def test_zero_generated_and_empty_rows_need_no_solution():
    old,new,e=pair([],{});assert old()==new()==[];assert e['m'].calls==0
    old,new,e=pair([2],{('A',0):[(0,1)]},{('A',0):True});assert old()==new()==[];assert e['m'].calls==0

def test_fresh_values_each_solve_and_append_only_columns():
    old,new,e=pair([.2],{('A',0):[(0,1)]})
    assert old()==new()==[]
    e['variables'][0].x=1.2;assert old()==new()==[('A',0)]
    e['variables'][0].x=.2
    v=Var(1.1);e['variables'].append(v);e['incidence'][('A',1)]=[(v,1)]
    assert old()==new()==[('A',1)]
    e['cap_rows'][('A',1)]=True;assert old()==new()==[]
    assert e['m'].calls==4

def test_repeated_incidence_reads_replaced_by_one_bulk_read():
    old,new,e=pair([.4,.2],{('A',i):[(0,1),(1,1)] for i in range(90)})
    assert old()==[];assert sum(v.reads for v in e['variables'])==180
    assert new()==[];assert sum(v.reads for v in e['variables'])==180;assert e['m'].calls==1

def test_randomized_oracle_and_signed_numerical_values():
    rng=random.Random(20261211)
    for _ in range(200):
        xs=[rng.choice([0.,-1e-9,rng.random(),1.]) for j in range(70)]
        inc={(rng.choice(['A','B','closed']),j):[(rng.randrange(70),rng.choice([1,2,3])) for k in range(rng.randrange(45))] for j in range(80)}
        rows={k:True for k in list(inc)[::4]}
        old,new,e=pair(xs,inc,rows);assert old()==new()


def test_actual_gurobi_bulk_values_reoptimization_and_new_column():
    gp=pytest.importorskip('gurobipy')
    with gp.Env(empty=True) as ge:
        ge.setParam('OutputFlag',0);ge.start()
        with gp.Model(env=ge) as m:
            a=m.addVar(lb=.4,ub=.4);b=m.addVar(lb=.2,ub=.2);variables=[a,b]
            incidence={('A',0):[(a,1),(b,1)],('A',1):[(a,3)]}
            env=dict(variables=variables,m=m,incidence=incidence,cap_rows={},plugs={'A':1},viol_tol=1e-6)
            old=function(ORIGINAL,dict(env));new=function(PATCHED,dict(env))
            m.optimize();assert old()==new()==[('A',1)]
            a.LB=a.UB=.1;m.optimize();assert old()==new()==[]
            c=m.addVar(lb=1.1,ub=1.1);variables.append(c);incidence[('A',2)]=[(c,1)]
            m.optimize();assert old()==new()==[('A',2)]

def test_full_cg_driver_generates_plug_row_adds_column_and_certifies(tmp_path):
    """Real driver/Gurobi master, exact finite-route pricing fixture; no vehicle-physics claim."""
    import hashlib,json,time
    from types import SimpleNamespace
    pytest.importorskip('gurobipy')
    class ExactPricing:
        def __init__(self,**kwargs):pass
        def price(self,point,call,smoothing,rc_eps,**kwargs):return call(point),{},True
    def occ(r):return {(s,minute):count for s,minute,count in r['capacity_occupancy']}
    def route(trip,cost,minute):return dict(trips=[trip],cost=cost,terminal_energy_kwh=0.,capacity_occupancy=[['A',minute,1]])
    routes=[route(0,100001.,10),route(1,100002.,10),route(1,100004.,11)]
    class Net:
        plugs={'A':1};g=240.;problem=SimpleNamespace(trips=[0,1]);last_stats={}
        column_occupancy=staticmethod(occ)
        audit_column=staticmethod(lambda r:r)
        def capacity_terminal_batch(self,duals,cap,terminal_dual,route_dual,objective,limit):
            batch=[]
            for record in routes:
                rc=(record['cost'] if objective=='combined-cost' else 0.)-sum(duals[t] for t in record['trips'])-route_dual
                rc+=sum(cap.get(k,0.)*c for k,c in occ(record).items())
                batch.append({'record':dict(record),'rc':rc})
            return sorted(batch,key=lambda item:item['rc'])[:limit]
    def load_run(old):
        tree=ast.parse(PATCHED.read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        if old:
            node=ast.parse(textwrap.dedent(inspect.getsource(reference))).body[0];node.name='violated'
            run.body=[node if isinstance(n,ast.FunctionDef) and n.name=='violated' else n for n in run.body]
        def save(path,value):Path(path).write_text(json.dumps(value))
        env=dict(Path=Path,time=time,os=os,json=json,defaultdict=defaultdict,BIG_M=1e8,record_occupancy=occ,
                 audit_energy=lambda net,r:r,Stabilizer=ExactPricing,sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(),save=save,
                 add_columns=lambda batch,add,eps,partial:sum(add(item['record']) for item in batch if item['rc'] < -eps))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[run],type_ignores=[])),str(PATCHED),'exec'),env)
        return env['run']
    results=[]
    for old,label in [(True,'reference'),(False,'bulk')]:
        out=tmp_path/label
        summary=load_run(old)(Net(),out,target=0.,fleet_cap=2,cg_seconds=30.,mip_seconds=None,seeds=routes[:2],max_iters=30)
        history=json.loads((out/'iterations.json').read_text())
        events=[(h['event'],h['rows_added']) for h in history if 'event' in h]
        trajectory=[(h['phase'],h.get('rmp_objective'),h.get('min_reduced_cost'),h.get('columns'),h.get('plug_rows')) for h in history]
        results.append((summary['cg_stop'],summary['cg_pricing_certified'],summary['columns'],summary['plug_rows_generated'],summary['weighted_full_graph_capacity_lp_lower_bound'],events,trajectory))
    assert results[0]==results[1]
    assert results[0][:5]==('pricing_certified',True,3,1,200005.)
    assert results[0][5]==[('plug_rows_added',1)]
