"""Evaluate nominal and robust plans with common scheduled-arrival preferences."""
import json
import sys

from certify import booking_choices
from run import tasks, OUT, DATA, build, save
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import psutil

TABLES = OUT / 'tables'


def nominal(group):
    path = OUT / 'matched' / (group['id'] + '.json')
    if not path.exists():
        prior = json.loads((OUT / 'annual' / path.name).read_text())['runs']['nominal']
        net, held, meta = build(group, DATA / 'panel')
        results = booking_choices(net.select([0]), held, meta, prior)
        save(path, results)
    return group['id']


def compare(ids, robust, pilot):
    rows = []
    for key in ids:
        baseline = json.loads((OUT / 'matched' / (key + '.json')).read_text())
        for sign in ['early', 'late']:
            for rule, run in [('nominal', baseline[sign]), ('robust', robust[key][sign])]:
                row = dict(id=key, preference=sign, rule=rule, status=run['status'], delta=run.get('delta'))
                for metric in ['residual', 'demand', 'delivery', 'short', 'kg']:
                    row[metric] = run.get('test', {}).get(metric)
                rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / ('matched_pilot.csv' if pilot else 'matched.csv'), index=False)
    print(frame.groupby(['rule','status']).size())
    print('largest change in primary objective', frame.delta.abs().max(), 'largest evaluation residual', frame.residual.max())
    assert frame.status.eq('optimal').all()
    assert frame.delta.abs().max() < 1e-7 and frame.residual.max() < 1e-6
    assert frame.groupby('id').demand.nunique().max() == 1
    frame['met'] = frame.short < 1e-7
    sums = frame.groupby(['preference', 'rule'])[['delivery','short','kg','met']].sum()
    print(sums.assign(pooled=sums.kg / sums.delivery))
    if not pilot:
        assert len(ids) == 64


if __name__ == '__main__':
    pilot = '--pilot' in sys.argv
    robust = {r['id']: r for r in json.loads((TABLES / 'prefix.json').read_text()) if 'early' in r}
    selected = [g for _,key,g in tasks('annual') if key in robust and (not pilot or key.startswith('01-'))]
    workers = max(1, min(4, len(selected), psutil.cpu_count(logical=False) - 1, int(psutil.virtual_memory().available / 2e9)))
    with ProcessPoolExecutor(workers) as pool:
        ids = list(pool.map(nominal, selected))
    compare(ids, robust, pilot)
