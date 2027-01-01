"""Finite-support recovery. One column per admissible commodity path."""
from dataclasses import dataclass, replace
from itertools import combinations, product
from time import perf_counter, process_time
from pathlib import Path
import json
import math
import os
import highspy as hs
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results'
INF = float('inf')
TOL = 1e-7


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    def sanitize(item):
        if isinstance(item, dict):
            return {k: sanitize(v) for k, v in item.items()}
        if isinstance(item, (list, tuple, np.ndarray)):
            return [sanitize(v) for v in item]
        if isinstance(item, np.generic):
            return sanitize(item.item())
        return None if isinstance(item, float) and not math.isfinite(item) else item
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(sanitize(record), ensure_ascii=False, allow_nan=False), encoding='utf8')
    tmp.replace(path)


@dataclass
class Network:
    D: np.ndarray   # demand incidence
    A: np.ndarray   # physical use
    c: np.ndarray   # path cost
    K: np.ndarray   # nominal unit capacity
    f: np.ndarray   # activation price
    h: np.ndarray   # reservation price
    d: np.ndarray   # state by demand
    b: np.ndarray   # state by unit capacity

    def select(self, states):
        return replace(self, d=self.d[states], b=self.b[states])

    def paths(self, indices):
        return replace(self, D=self.D[:, indices], A=self.A[:, indices], c=self.c[indices])

    def cost(self, z):
        return np.r_[self.f, self.h] @ z

    @property
    def full(self):
        return np.r_[np.ones(len(self.K)), self.K]


def shock(n, budget, signs):
    for count in range(min(n, budget) + 1):
        for which in combinations(range(n), count):
            for values in product(signs, repeat=count):
                vector = np.zeros(n)
                vector[list(which)] = values
                yield vector


def matrices(instance, signed=True, scale=1, price=1, sample=None, seed=0):
    items, supply = instance.demands, instance.resources
    paths = instance.paths
    D = np.array([[float(i.demand_id == p.demand_id) for p in paths] for i in items])
    A = np.array([[p.resource_usage.get(r.resource_id, 0.) for p in paths] for r in supply])
    K = np.array([r.nominal_capacity * scale for r in supply])
    base = np.array([i.nominal_quantity for i in items])
    delta = np.array([i.demand_deviation for i in items])
    loss = np.array([r.capacity_deviation * scale for r in supply])
    ds = list(shock(len(items), 1, [1, -1] if signed else [1]))
    bs = list(shock(len(supply), 1, [1]))
    size = len(ds) * len(bs)
    indices = np.arange(size)
    if sample and size > sample:
        indices = np.r_[0, np.random.default_rng(seed).choice(size-1, sample-1, replace=False)+1]
    pairs = [divmod(int(j), len(bs)) for j in indices]
    return Network(D, A, np.array([p.transport_cost for p in paths]), K,
                   np.array([r.fixed_cost_per_unit * price for r in supply]),
                   np.array([r.reservation_cost_per_unit for r in supply]),
                   np.array([base + delta*ds[i] for i, j in pairs]),
                   np.array([K - loss*bs[j] for i, j in pairs]))


class Solver:
    def __init__(self, c, A, rhs, binary=0, fixed=None, lower=None):
        m = self.m = hs.Highs()
        for key, value in dict(output_flag=False, threads=1, mip_rel_gap=1e-9,
                               mip_abs_gap=1e-9, mip_feasibility_tolerance=1e-8,
                               primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9).items():
            m.setOptionValue(key, value)
        lo, hi = np.zeros(len(c)), np.full(len(c), INF)
        hi[:binary] = 1.
        if fixed is not None:
            lo[:len(fixed)] = hi[:len(fixed)] = fixed
        if lower is not None:
            lo[:] = lower
        m.addCols(len(c), np.asarray(c, float), lo, hi, 0, [], [], [])
        if binary and fixed is None:
            m.changeColsIntegrality(binary, np.arange(binary, dtype=np.int32), np.ones(binary, dtype=np.uint8))
        self.add(A, rhs)

    def add(self, A, rhs):
        a = sp.csr_matrix(A)
        assert a.shape == (len(rhs), self.m.getNumCol())
        if self.m.addRows(len(rhs), np.full(len(rhs), -INF), np.asarray(rhs, float),
                          a.nnz, a.indptr, a.indices, a.data) == hs.HighsStatus.kError:
            raise ValueError('invalid row')

    def solve(self, limit=30, rhs=None):
        m = self.m
        if rhs is not None:
            m.changeRowsBounds(len(rhs), np.arange(len(rhs), dtype=np.int32), np.full(len(rhs), -INF), rhs)
        # HiGHS charges previous run time to a reused model's solver clock.
        m.setOptionValue('time_limit', m.getRunTime()+max(0., limit))
        m.run()
        status = m.getModelStatus()
        info = m.getInfo()
        sol = m.getSolution()
        tag = {hs.HighsModelStatus.kOptimal:'optimal', hs.HighsModelStatus.kInfeasible:'infeasible',
               hs.HighsModelStatus.kTimeLimit:'timeout'}.get(status, str(status))
        ok = info.primal_solution_status == hs.SolutionStatus.kSolutionStatusFeasible
        return dict(status=tag, x=np.array(sol.col_value) if ok else None,
                    objective=m.getObjectiveValue() if ok else INF,
                    dual=np.array(sol.row_dual), nodes=max(info.mip_node_count, 0),
                    bound=m.getObjectiveValue() if tag == 'optimal' else info.mip_dual_bound)


def identity(size):
    return sp.eye(size, format='csr')


def extensive(net, rho=.8, *, fixed=None, weights=None, static=False, floor=0.,
              limit=30, budget=INF, relax_shared=False, discrete=False, budget_prices=None, tie=None):
    """Risk-neutral weights or worst case. Static uses a common recourse vector."""
    start, cpu = perf_counter(), process_time()
    n, p = net.D.shape
    k, r = net.b.shape
    if static:
        rhs = np.max(net.d.sum(1)) * rho
        demand = net.d.min(0)
        if demand.sum() < rhs - TOL:
            return dict(status='infeasible', objective=INF, z=None)
        net = replace(net, b=net.b.min(0, keepdims=True), d=demand[None])
        k, rho = 1, rhs / max(demand.sum(), 1e-12)
    A = net.A
    if relax_shared:
        A = np.vstack([A*row for row in net.D])
    repeat = n if relax_shared else 1
    supply = sp.kron(np.ones((k*repeat, 1)), identity(r))
    available = sp.diags(np.repeat(net.b, repeat, axis=0).ravel()) @ supply
    flows = sp.kron(identity(k), A)
    orders = sp.kron(identity(k), net.D)
    tally = sp.kron(identity(k), np.ones((1,p)))
    costs = sp.kron(identity(k), net.c[None])
    block = [[-sp.diags(net.K), identity(r), None, None],
             [None, None, None, orders],
             [-available, None, None, flows],
             [None, -supply, None, flows],
             [None, None, None, -tally],
             [None, None, -np.ones((k,1)), costs]]
    rhs = np.r_[np.zeros(r), net.d.ravel(), np.zeros(2*k*r*repeat), -rho*net.d.sum(1), np.zeros(k)]
    if floor:
        block.append([None, None, None, -orders])
        rhs = np.r_[rhs, -floor*net.d.ravel()]
    if budget < INF:
        prices_f, prices_h = (net.f, net.h) if budget_prices is None else budget_prices
        block.append([prices_f[None], prices_h[None], None, None])
        rhs = np.r_[rhs, budget]
    obj = np.r_[net.f,net.h,1.,np.zeros(k*p)]
    if weights is not None:
        obj[2*r:] = np.r_[0., np.kron(weights, net.c)]
    matrix = sp.bmat(block,format='csr')
    if tie is not None:
        priority, optimum = tie
        matrix = sp.vstack([matrix, sp.csr_matrix(obj[None])], format='csr')
        rhs = np.r_[rhs, optimum + 1e-9]
        obj = np.r_[priority, np.zeros(len(obj)-r)]
    engine = Solver(obj, matrix, rhs, r, fixed)
    if discrete:
        engine.m.changeColsIntegrality(r, np.arange(r,2*r,dtype=np.int32), np.ones(r,dtype=np.uint8))
    build = perf_counter()-start
    ans = engine.solve(limit-build)
    x = ans.pop('x')
    ans.pop('dual')
    residual = None
    ans.update(z=None, flow=None)
    if x is not None:
        residual = max(np.max(matrix@x - rhs), -x.min(), max(abs(np.rint(x[:r])-x[:r]), default=0))
        assert residual < 1e-5, residual
        ans.update(z=x[:2*r], flow=x[2*r+1:].reshape(k,p))
    ans.update(wall=perf_counter()-start, cpu=process_time()-cpu, build=build, rows=len(rhs),
               cols=len(obj), nz=matrix.nnz, residual=residual)
    return ans


def dispatch(net, s, z, rho=.8, maximum=False, floor=0., fixed_cost=None, fairness=False):
    d = net.d[s]
    n, p = net.D.shape
    cap = np.minimum(net.b[s]*z[:len(net.K)],z[len(net.K):])
    if p == 0:
        return dict(status='optimal' if maximum or d.sum()*rho == 0 else 'infeasible',
                    x=np.zeros(0), objective=0., dual=np.zeros(n+len(cap)))
    mat = np.vstack((net.D, net.A))
    rhs = np.r_[d, cap]
    obj = -np.ones(p) if maximum else net.c
    if not maximum:
        mat = np.vstack((mat, -np.ones(p)))
        rhs = np.r_[rhs,-d.sum()*rho]
    if floor:
        mat = np.vstack((mat,-net.D))
        rhs = np.r_[rhs, -d*floor]
    if fixed_cost is not None:
        mat = np.vstack((mat,net.c))
        rhs = np.r_[rhs,fixed_cost+1e-8]
    if fairness:
        mat = np.block([[mat,np.zeros((len(rhs),1))],[-net.D,d[:,None]]])
        rhs = np.r_[rhs,np.zeros(n)]
        obj = np.r_[np.zeros(p),-1.]
    return Solver(obj, mat, rhs).solve()


def service(net, s, rho=.8):
    """Exact full-activation ceiling and common capacity multiplier (may exceed one)."""
    d = net.d[s]
    if d.sum() == 0:
        return 1.,0.
    maximum = dispatch(net,s,net.full,maximum=True)
    assert maximum['status']=='optimal'
    ceiling = -maximum['objective']/d.sum()
    if not net.c.size:
        return ceiling,INF
    p = len(net.c)
    mat = np.block([[net.D,np.zeros((len(d),1))], [net.A,-net.b[s,:,None]], [-np.ones((1,p)),np.zeros((1,1))]])
    eta = Solver(np.r_[np.zeros(p),1.],mat,np.r_[d,np.zeros(len(net.K)),-rho*d.sum()]).solve()
    return ceiling,eta['objective']


def decompose(net,rho=.8,*,strengthen=False,limit=30,initial_states=None):
    start,cpu = perf_counter(),process_time()
    n,p = net.D.shape
    k,r = net.b.shape
    master = Solver(np.r_[net.f,net.h,1.],np.c_[-np.diag(net.K),np.eye(r),np.zeros(r)],np.zeros(r),r)
    target = rho*net.d.sum(1)
    base = np.vstack([net.D,net.A,net.A])
    volume = Solver(-np.ones(p),base,np.zeros(n+2*r))
    cost = Solver(net.c,np.vstack([base,-np.ones(p)]),np.zeros(n+2*r+1))
    if strengthen:
        # Every path consumes at least this many resource units.
        master.add(np.array([np.r_[np.zeros(r),-np.ones(r),0.],np.r_[np.zeros(2*r),-1.]]),
                   [-net.A.sum(0).min()*target.max(),-net.c.min()*target.max()])
    seen = set()
    trace = []
    upper,lower,best = INF,0.,None
    feas = opt = calls = nodes = 0
    master_time = sub_time = 0.
    # Delay additional states until all active cuts hold at a master optimum.
    active = set(range(k) if initial_states is None else map(int, initial_states))
    if not active or min(active) < 0 or max(active) >= k:
        raise ValueError('Invalid initial state indices')
    complete_passes = 0
    status = 'timeout'
    build = perf_counter()-start
    def left():
        return limit-(perf_counter()-start)
    while left()>0:
        tick = perf_counter()
        solution = master.solve(left())
        master_time += perf_counter()-tick
        nodes += solution['nodes']
        if solution['status'] != 'optimal':
            status = solution['status']
            if status=='timeout':
                lower = max(lower,solution['bound'])
            break
        lower = max(lower,solution['objective'])
        z = solution['x'][:-1]
        theta = solution['x'][-1]
        tick = perf_counter()
        rows,limits = [],[]
        worst = 0.
        largest = 0.
        def scan():
            yield from sorted(active)
            if not rows and len(active) < k:
                yield from sorted(set(range(k)) - active)

        checked = 0
        for s in scan():
            checked += 1
            rhs = np.r_[net.d[s],net.b[s]*z[:r],z[r:]]
            rec = cost.solve(left(),np.r_[rhs,-target[s]])
            calls += 1
            feasible = rec['status'] == 'optimal'
            if feasible:
                worst = max(worst,rec['objective'])
                residual = rec['objective']-theta
            elif rec['status']=='infeasible':
                worst = INF
                rec = volume.solve(left(),rhs)
                calls += 1
                if rec['status']!='optimal':
                    status = rec['status']
                    break
                residual = rec['objective']+target[s]
            else:
                status = rec['status']
                break
            largest = max(largest,residual)
            if residual <= TOL:
                continue
            active.add(s)
            y = rec['dual']
            slope = np.r_[net.b[s]*y[n:n+r],y[n+r:n+2*r]]
            row = np.r_[slope,-float(feasible)]
            bound = slope@z-rec['objective']-(0 if feasible else target[s])
            key = tuple(np.round(np.r_[row,bound],11))
            if key not in seen:
                seen.add(key)
                rows.append(row)
                limits.append(bound)
                if feasible:
                    opt += 1
                else:
                    feas += 1
        else:
            sub_time += perf_counter()-tick
            if checked == k:
                complete_passes += 1
            if checked == k and worst+net.cost(z)<upper:
                upper,best = worst+net.cost(z),z
            trace.append([len(trace)+1,lower,upper,feas,opt,largest,perf_counter()-start])
            if lower > upper+1e-5:
                raise ArithmeticError((lower,upper))
            if math.isfinite(upper) and upper-lower<=TOL*(1+abs(upper)):
                status='optimal'
                break
            if not rows:
                status='residual_check'
                break
            master.add(rows,limits)
            continue
        sub_time += perf_counter()-tick
        break
    return dict(status=status,objective=upper,bound=lower,z=best,iterations=len(trace),feas=feas,opt=opt,
                active=len(active),complete=complete_passes,
                nodes=nodes,trace=trace,calls=calls,master=master_time,sub=sub_time,build=build,
                wall=perf_counter()-start,cpu=process_time()-cpu)


def reduce_paths(net,convex=False):
    """Path list already enforces deadlines. Certify replacements by final survivors."""
    keep = []
    cert = {}
    profiles = np.vstack((net.A,net.c))
    for row in net.D:
        active = list(map(int,np.flatnonzero(row)))
        order = sorted(active,key=lambda j:(profiles[:,j].sum(),j))
        pool = []
        for j in order:
            for i in pool:
                if np.all(profiles[:,i]<=profiles[:,j]):
                    cert[j]={i:1.}
                    break
            else:
                pool.append(j)
        if convex:
            for j in list(pool):
                others = [i for i in pool if i!=j and np.all((net.A[:,j]>0)|(net.A[:,i]==0))]
                if len(others)<2:
                    continue
                mat = np.vstack((profiles[:,others],-np.ones(len(others))))
                check = Solver(np.ones(len(others)),mat,np.r_[profiles[:,j],-1.]).solve()
                if check['status']=='optimal':
                    pool.remove(j)
                    cert[j] = {i:w for i,w in zip(others,check['x']) if w>1e-10}
        keep.extend(pool)
    for j in reversed(cert):
        replacement = {}
        for i,w in cert[j].items():
            for t,a in cert.get(i,{i:1.}).items():
                replacement[t]=replacement.get(t,0.)+w*a
        assert set(replacement)<=set(keep) and abs(sum(replacement.values())-1)<1e-7
        assert np.max(sum(profiles[:,i]*w for i,w in replacement.items())-profiles[:,j])<1e-7
        cert[j]=replacement
    return net.paths(sorted(keep)),cert
