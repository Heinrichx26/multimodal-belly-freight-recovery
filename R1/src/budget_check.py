"""Compare direct robust deadline tests with explicit state-by-state separation."""
import json
import sys

import numpy as np
import pandas as pd

from aviation import build, states
from model import DATA, OUT
from run import tasks


def largest_sum(values, budget):
    return np.sort(values, axis=1)[:, ::-1][:, :budget].sum(axis=1)


def deadline_margin(eligible, demand, capacity, order_group, service_group, plan,
                    demand_budget, loss_budget, target=0.8, shock=0.15):
    """Return required minus protected volume at each deadline in the worst case."""
    units, reserve = np.split(plan, 2)
    assert np.all(reserve <= capacity * units + 1e-7)
    prefix = np.tri(len(demand))
    weights = prefix - (1 - target)
    demand_effect = (weights * (shock * demand)) @ np.eye(3)[order_group]
    loss = np.maximum(reserve - capacity * (1 - shock) * units, 0)
    supply_effect = (eligible * loss) @ np.eye(3)[service_group]
    return (weights @ demand - eligible @ reserve
            + largest_sum(np.abs(demand_effect), demand_budget)
            + largest_sum(supply_effect, loss_budget))


def check_batch(folder, batch):
    history = json.loads((OUT / folder / (batch['id'] + '.json')).read_text())
    if not history['runs']:
        return
    net, _, meta = build(batch, DATA / 'panel')
    eligible = (net.D @ net.A.T > 0).astype(int)
    assert np.all(np.diff(eligible, axis=0) >= 0)
    demand = net.d[0]
    order_group = 3 * np.arange(len(demand)) // len(demand)
    service_group = np.array([o['group'] for o in meta['options']])
    plans = {'full': net.full}
    for key in ['nominal', 'robust']:
        answer = history['runs'][key]
        if answer['status'] == 'optimal':
            plans[key] = np.array(answer['z'])
    for gd in range(4):
        for gc in range(4):
            loads, supply = states(demand, net.K, service_group, gd, gc)
            if gd == gc == 1:
                np.testing.assert_allclose(loads, net.d)
                np.testing.assert_allclose(supply, net.b)
            required = np.cumsum(loads, axis=1) - .2 * loads.sum(axis=1, keepdims=True)
            for name, plan in plans.items():
                units, reserve = np.split(plan, 2)
                effective = np.minimum(supply * units, reserve)
                enumerated = (required - effective @ eligible.T).max(axis=0)
                direct = deadline_margin(eligible, demand, net.K, order_group, service_group, plan, gd, gc)
                error = np.abs(enumerated - direct).max()
                assert error < 1e-7, (batch['id'], name, gd, gc, error)
                yield dict(batch=batch['id'], plan=name, demand_budget=gd, loss_budget=gc,
                           states=len(loads), deadlines=len(demand), discrepancy=error,
                           shortfall=max(0., direct.max()))


if __name__ == '__main__':
    pilot = '--pilot' in sys.argv
    rows = []
    for name in ['anchor', 'annual']:
        for folder, key, batch in tasks(name):
            if pilot and key not in {'01-00', '06-00', '01-01', '01-02'}:
                continue
            rows.extend(check_batch(folder, batch))
    result = pd.DataFrame(rows)
    base = result.query('demand_budget == 1 and loss_budget == 1')
    print(base.groupby('plan').agg({'batch':'count','states':'sum','shortfall':'max'}))
    print(len(result), result.deadlines.sum(), result.discrepancy.max())
    if not pilot:
        assert base[base.plan == 'full'].states.sum() == 1639
        assert (base[base.plan == 'full'].shortfall > 1e-7).sum() == 10
    file = 'budget_pilot.csv' if pilot else 'budget_check.csv'
    folder = OUT / 'tables'
    folder.mkdir(parents=True, exist_ok=True)
    result.to_csv(folder / file, index=False)
