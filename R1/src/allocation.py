"""Audit order-level service and both dispatch orders at fixed robust bookings."""
import json
import sys

import numpy as np
import pandas as pd

from aviation import build
from model import DATA, OUT, TOL, dispatch
from policies import fairness, sequential
from run import tasks


def audit_batch(group, key, batch, orders, loads, observed):
    record = json.loads((OUT / group / (key + '.json')).read_text())
    booking = record['runs'].get('robust')
    if not booking or booking['status'] != 'optimal':
        return
    net, held, meta = build(batch, DATA / 'panel')
    plan = np.array(booking['z'])
    cost = net.cost(plan)
    reserved = plan[len(net.K):]
    timely = net.D @ (net.A.T @ reserved)
    assert meta['deadline'].tolist() == sorted(meta['deadline'])
    worst = booking['worst']
    values = []
    for state, demand in enumerate(net.d):
        joint = dispatch(net, state, plan)
        assert joint['status'] == 'optimal', (key, state, joint['status'])
        values.append(joint['objective'])
        bounds = fairness(net, state, plan, joint)
        forward = sequential(net, state, plan)
        reverse = sequential(net, state, plan, reverse=True)
        if state == worst:
            np.testing.assert_allclose(bounds['items'], booking['fair']['items'], atol=TOL)
            for result, previous in zip([forward, reverse], booking['sequence']):
                np.testing.assert_allclose(result['volume'], previous['volume'], atol=TOL)
        for policy in [forward, reverse]:
            if policy['short'] <= TOL:
                assert policy['cost'] >= joint['objective'] - TOL
        orders.append(dict(group=group, batch=key, state=state, selected=state == worst,
                           target=0.8 * demand.sum(), preparation=cost, joint=joint['objective'],
                           forward=forward['cost'], forward_short=forward['short'],
                           reverse=reverse['cost'], reverse_short=reverse['short']))
        for i, weight, ratio, low, high, balanced in bounds['items']:
            assert low - TOL <= min(ratio, balanced) <= max(ratio, balanced) <= high + TOL
            if timely[i] <= TOL:
                assert high <= TOL
            loads.append(dict(group=group, batch=key, state=state, load=i, tons=weight,
                              timely_reserved=timely[i], share=ratio, lower=low, upper=high,
                              balanced=balanced))
    assert len(values) == meta['states']
    assert abs(cost + max(values) - booking['objective']) < TOL
    test = booking['test']
    delivery = np.array(test['volume'])
    assert abs(delivery.sum() - test['delivery']) < TOL
    assert np.all(delivery <= held.d[0] + TOL)
    for i, tons in enumerate(held.d[0]):
        if tons > 0:
            observed.append(dict(group=group, batch=key, load=i, tons=tons, delivered=delivery[i],
                                 share=delivery[i] / tons, met=test['short'] <= TOL))


def audit(pilot):
    orders, loads, observed = [], [], []
    for group in ['anchor', 'annual']:
        for folder, key, batch in tasks(group):
            if pilot and key not in {'01-00', '01-01', '08-09', '12-10'}:
                continue
            audit_batch(folder, key, batch, orders, loads, observed)
    states = pd.DataFrame(orders)
    shares = pd.DataFrame(loads)
    evaluated = pd.DataFrame(observed)
    if not pilot:
        assert states.groupby('group').size().to_dict() == {'anchor': 294, 'annual': 1183}
        assert states.batch.nunique() == 76
    for group, frame in states.groupby('group'):
        print(group, len(frame), 'states')
        peak = frame.groupby('batch')[['joint', 'forward', 'reverse', 'forward_short', 'reverse_short']].max()
        for rule in ['forward', 'reverse']:
            missing = rule + '_short'
            served = peak[missing] <= TOL
            print(rule, 'missed states and batches', (frame[missing] > TOL).sum(), (~served).sum(),
                  'sum of worst deficits', peak[missing].sum(),
                  'largest cost gap on feasible batches', (peak[rule] - peak.joint)[served].abs().max())
        sample = shares[shares.group == group]
        print(len(sample), 'load-state pairs, zero shares')
        print((sample[['share', 'upper', 'balanced']] <= TOL).sum())
        print('evaluation', evaluated[evaluated.group == group].share.describe())
    directory = OUT / 'tables'
    directory.mkdir(exist_ok=True, parents=True)
    suffix = '_pilot.csv' if pilot else '.csv'
    for name, table in [('dispatch_order', states), ('load_states', shares), ('load_evaluation', evaluated)]:
        table.to_csv(directory / (name + suffix), index=False)


if __name__ == '__main__':
    audit('--pilot' in sys.argv)
