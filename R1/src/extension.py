"""Price a longer deadline while preserving all original vehicle and space commitments."""
from reserve import (OUT, DATA, tasks, calendar, build, np, json, replace, measure,
                     independent_loss_check, add_reserve, save)
import sys


def longer_window(group, decisions, side):
    _, _, current = build(group, DATA/'panel')
    net, held, extended = build(group, DATA/'panel', hours=48)
    choice = decisions[side]['robust']
    active, booked = np.split(np.asarray(choice['z']),2)
    original = {tuple(o['key']):(u,q) for o,u,q in zip(current['options'], active, booked)}
    services = extended['options']
    assert original.keys() <= {tuple(o['key']) for o in services}
    carried = np.array([original.get(tuple(o['key']), (0.,0.)) for o in services]).T
    allowed = np.array([o['mode']!='truck' or u>.5 for o,u in zip(services,carried[0])])
    restricted = replace(net,K=net.K*allowed,b=net.b*allowed)
    priority = np.array([(o['time']-extended['at'])/1440 for o in services])
    if side=='late':
        priority *= -1
    result = add_reserve(restricted,extended,carried.ravel(),priority)
    if result['status']=='optimal':
        independent_loss_check(net,extended,result['z'])
        result.update(measure(net,held,extended,result['z']))
        assert abs(result['fixed']-choice['fixed']) < 1e-6 and result['worst'] < 1e-6
        assert result['short'] <= choice['short']+1e-6
    return result


if __name__=='__main__':
    pilot = '--pilot' in sys.argv
    checks = json.loads((OUT/'tables/protection.json').read_text())
    sample = {'v01-003','v01-004','06-05'}
    changed = {}
    for group in [g for _,key,g in tasks('annual')] + list(calendar()):
        key = group['id']
        if key not in checks or (pilot and key not in sample):
            continue
        path = OUT/'extension'/(key+'.json')
        if path.exists():
            changed[key] = json.loads(path.read_text())
            continue
        result = {}
        for side in ('early','late'):
            if 'fixed_trucks48' in checks[key][side]:
                decisions = json.loads((OUT/'reserve'/path.name).read_text())['decisions']
                result[side] = longer_window(group, decisions, side)
        if result:
            save(path,result)
            changed[key] = result
    for label in ('early','late'):
        records = [v[label] for v in changed.values() if label in v]
        feasible = [v for v in records if v['status']=='optimal']
        print(label,len(records),len(feasible),sum(v['short']<1e-7 for v in feasible),
              sum(v['delivery'] for v in feasible),sum(v['kg'] for v in feasible))
