"""Check the effect of additional space and identify which commitments must change."""
import json
import sys
from reserve import (OUT, DATA, build, tasks, calendar, top_up, prefix, measure,
                     exposure, np, save)


def capacity_check(net, meta, committed):
    # Use all flights and the previously committed trucks at full capacity.
    units = np.array([float(o['mode'] != 'truck' or tuple(o['key']) in committed)
                      for o in meta['options']])
    return exposure(net, meta, np.r_[units, units * net.K])[0]


def analyse(group, record):
    net, held, meta = build(group, DATA/'panel')
    clocks = np.array([(o['time']-meta['at'])/1440 for o in meta['options']])
    comparison = {}
    for direction, label in [(1, 'early'), (-1, 'late')]:
        choices = record['decisions'][label]
        nominal = np.array(choices['nominal']['z'])
        robust = np.array(choices['robust']['z'])
        extra = net.cost(robust)-net.cost(nominal)
        assert extra >= -1e-7
        funded = top_up(net, nominal, extra, direction * clocks)
        assert net.cost(funded) <= net.cost(robust)+1e-7
        trial = measure(net, held, meta, funded)
        result = {'funded': trial}
        for name, z in [('nominal', nominal), ('funded', funded), ('robust', robust)]:
            result[name+'_share'] = min(prefix(net, z)[0]/net.d.sum(1))
        assert result['robust_share'] >= .8-1e-7
        active = np.rint(robust[:len(net.K)])
        result['current_full'] = exposure(net, meta, np.r_[active,active*net.K])[0]
        committed = {tuple(o['key']) for o,u in zip(meta['options'],active) if u and o['mode']=='truck'}
        result['fixed_trucks'] = capacity_check(net, meta, committed)
        if result['fixed_trucks'] < .8-1e-7:
            longer, _, future = build(group, DATA/'panel', hours=48)
            result['fixed_trucks48'] = capacity_check(longer, future, committed)
            result['unrestricted48'] = exposure(longer, future, longer.full)[0]
        comparison[label] = result
    return comparison


if __name__=='__main__':
    pilot = '--pilot' in sys.argv
    sample = {'01-01','10-04','12-10','v01-003','v01-004','v10-050'}
    changes = {}
    groups = [g for _,key,g in tasks('annual')] + list(calendar())
    for group in groups:
        key = group['id']
        path = OUT/'reserve'/(key+'.json')
        if (pilot and key not in sample) or not path.exists():
            continue
        record = json.loads(path.read_text())
        if record['status']=='paired':
            changes[key] = analyse(group, record)
    for side in ('early', 'late'):
        results = [v[side] for v in changes.values()]
        print(side,len(results),'attaining 80 percent')
        for metric in ['nominal_share','funded_share','robust_share','current_full',
                       'fixed_trucks','fixed_trucks48','unrestricted48']:
            available = [v[metric] for v in results if metric in v]
            print(metric, sum(x >= .8-1e-7 for x in available), len(available))
    save(OUT/'tables'/('protection_pilot.json' if pilot else 'protection.json'), changes)
