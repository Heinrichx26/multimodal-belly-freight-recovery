"""Pair complete-product solves and recheck the recorded sampled bookings."""
import argparse
from time import perf_counter
import json
from run import (tasks, generate_synthetic_instance, SyntheticDesign, matrices, reduce_paths,
                 Solver, extensive, decompose, shrink, save, OUT, np, psutil, ProcessPoolExecutor)
import pandas as pd


def verify(net, z):
    """Resolve maximum service and the least cost at each feasible state."""
    z = np.asarray(z)
    units, reservations = np.split(z, 2)
    assert abs(units - np.rint(units)).max() < 1e-6
    assert max(reservations - net.K * units) < 1e-6
    rows = np.vstack([net.D, net.A])
    volume = Solver(-np.ones(len(net.c)), rows, np.zeros(len(rows)))
    cost = Solver(net.c, np.vstack([rows, -np.ones(len(net.c))]), np.zeros(len(rows) + 1))
    shortages = []
    amounts = []
    for d, b in zip(net.d, net.b):
        rhs = np.r_[d, np.minimum(b * units, reservations)]
        required = 0.8 * d.sum()
        result = volume.solve(rhs=rhs)
        assert result['status'] == 'optimal'
        short = max(0., required + result['objective'])
        shortages.append(short)
        if short < 1e-7:
            result = cost.solve(rhs=np.r_[rhs, -required])
            assert result['status'] == 'optimal'
            amounts.append(result['objective'])
    failures = len(shortages) - len(amounts)
    return dict(misses=failures, worst=max(shortages),
                value=None if failures else net.cost(z) + max(amounts))


def solve(job, every=False):
    folder, key, design = job
    path = OUT / ('every' if every else 'complete') / (key + '.json')
    if path.exists():
        return key, 'cached'
    family, n, horizon, seed, scale, price, count = design
    base = json.loads((OUT / folder / path.name).read_text())
    previous = base['runs']['BDmix0']
    assert previous['status'] == 'optimal' and list(design) == base['job']
    Solver([1.], [[1.]], [1.]).solve()
    start = perf_counter()
    graph = generate_synthetic_instance(SyntheticDesign(family,n,horizon,seed), apply_dominance=False)
    full = matrices(graph, scale=scale, price=price)
    net, _ = reduce_paths(full, True)
    shared = perf_counter() - start
    size = len(net.d)
    assert size == base['size'] and len(net.c) == base['mix0']['kept']
    rng = np.random.default_rng(seed)
    sample = np.r_[0, rng.choice(size - 1, count - 1, replace=False) + 1]
    data = dict(key=key, loads=n, states=size, sampled=count, paths=len(net.c),
                shared=shared, sample_value=previous['objective'], runs={})
    orders = [('All',),('All',)] if every else [('EF','BD'), ('BD','EF')]
    for rep, order in enumerate(orders):
        for method in order:
            remaining = max(0., 30. - shared)
            if method == 'EF':
                run = shrink(extensive(net, limit=remaining))
            else:
                run = decompose(net, limit=remaining, initial_states=None if every else sample)
            run['total'] = run['wall'] + shared
            data['runs'][method+str(rep)] = run
    if every:
        paired = json.loads((OUT / 'complete' / path.name).read_text())
        data['test'] = paired['test']
    else:
        data['test'] = verify(net, previous['z'])
    values = []
    for name, run in data['runs'].items():
        if run['status'] == 'optimal':
            if not name.startswith('EF'):
                run['check'] = verify(net, run['z'])
                assert run['check']['misses'] == 0
                assert abs(run['check']['value'] - run['objective']) < 1e-5
            values.append(run['objective'])
    if every:
        values += [v['objective'] for v in paired['runs'].values() if v['status']=='optimal']
    if values:
        assert max(values) - min(values) < 1e-5
        assert min(values) >= previous['objective'] - 1e-5
    save(path, data)
    return key, [(name, run['status'], round(run['total'], 2)) for name,run in data['runs'].items()], data['test']


def summarise(jobs):
    rows = []
    for folder, key, _ in jobs:
        rec = json.loads((OUT / 'complete' / (key + '.json')).read_text())
        extra = json.loads((OUT / 'every' / (key + '.json')).read_text())
        for name,run in {**rec['runs'],**extra['runs']}.items():
            source = extra if name.startswith('All') else rec
            row = {k:v for k,v in source.items() if k not in ('runs','test')}
            row.update(method=name[:-1], repeat=int(name[-1]), pilot=folder=='medium',
                       sample_misses=rec['test']['misses'], sample_short=rec['test']['worst'],
                       sample_full_value=rec['test']['value'])
            row.update({k:v for k,v in run.items() if k not in ('trace','z','check')})
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'tables/complete.csv',index=False)
    print(frame.groupby(['loads','method','status']).total.agg(['size','median']))
    print(frame.drop_duplicates('key').groupby('loads').sample_misses.agg(['size','sum','max']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--every', action='store_true')
    args = parser.parse_args()
    pilots = list(tasks('medium'))
    jobs = [job for job in tasks('scale') if job[2][1] > 4]
    if args.summary:
        summarise(pilots + jobs)
    else:
        selected = pilots if args.pilot else jobs
        workers = max(1, min(5, psutil.cpu_count(logical=False) - 1, int(psutil.virtual_memory().available/6e9)))
        print('workers', workers, flush=True)
        with ProcessPoolExecutor(workers) as pool:
            for row in pool.map(solve, selected, [args.every]*len(selected)):
                print(row, flush=True)
