"""Check fixed bookings under nine loading conditions and compare paired policy records."""
from itertools import product
import json
import sys

import numpy as np
import pandas as pd

from aviation import build, score
from model import DATA, OUT, TOL
from run import tasks


def loading_cases(group, key, batch, booking):
    plan = np.asarray(booking['z'])
    expected = booking['test']
    capacities = {}
    volumes = {}
    for weight, fraction in product((190, 220, 250), (.25, .50, .75)):
        net, evaluation, meta = build(batch, DATA / 'panel', evaluation_loading=(weight, fraction))
        if not capacities:
            schedule = [option['key'] for option in meta['options']]
            supply = net.b
        assert schedule == [option['key'] for option in meta['options']]
        np.testing.assert_array_equal(supply, net.b)
        result = score(evaluation, meta, plan)
        if (weight, fraction) == (220, .50):
            for field in ['demand', 'delivery', 'maximum', 'short', 'kg']:
                assert abs(expected[field] - result[field]) <= TOL, (key, field)
        capacities[weight, fraction] = evaluation.b
        volumes[weight, fraction] = result['maximum']
        yield dict(group=group, batch=key, weight=weight, fraction=fraction,
                   tons=result['demand'], delivered=result['delivery'], deficit=result['short'],
                   maximum=result['maximum'], met=result['short'] <= TOL, kg=result['kg'])
    for case, space in capacities.items():
        for other, more in capacities.items():
            if case[0] >= other[0] and case[1] <= other[1]:
                assert (space <= more + TOL).all() and volumes[case] <= volumes[other] + TOL


def differences(key, runs):
    for left, right in [('lee', 'filom'), ('zhou', 'ding')]:
        for suffix in ['', '_time']:
            first, second = (runs[policy + suffix] for policy in [left, right])
            gaps = np.abs(np.array(first['z']) - second['z'])
            activation, reservation = np.split(gaps, 2)
            row = dict(batch=key, first=left + suffix, second=right + suffix,
                       activation=activation.max(), reservation=reservation.max())
            for column in ['used', 'volume', 'delivery', 'kg', 'short']:
                row[column] = np.max(np.abs(np.array(first['test'][column]) - second['test'][column]))
            yield row


def check(pilot):
    records, pairs = [], []
    for series in ['anchor', 'annual']:
        for group, key, batch in tasks(series):
            if pilot and key not in {'01-00', '01-01', '08-09', '12-10'}:
                continue
            runs = json.loads((OUT / group / (key + '.json')).read_text())['runs']
            if runs.get('robust', {}).get('status') != 'optimal':
                continue
            records.extend(loading_cases(group, key, batch, runs['robust']))
            if series == 'annual':
                pairs.extend(differences(key, runs))
    results = pd.DataFrame(records)
    gaps = pd.DataFrame(pairs)
    if not pilot:
        assert results.groupby('group').size().to_dict() == {'anchor': 108, 'annual': 576}
        assert len(gaps) == 256
    print(results.groupby(['group', 'weight', 'fraction'])[['delivered', 'deficit', 'met']].sum())
    print(gaps.iloc[:, 3:].le(TOL).groupby(gaps['first']).sum())
    suffix = '_pilot.csv' if pilot else '.csv'
    for name, frame in [('loading', results), ('policy_differences', gaps)]:
        frame.to_csv(OUT / 'tables' / (name + suffix), index=False)


if __name__ == '__main__':
    check('--pilot' in sys.argv)
