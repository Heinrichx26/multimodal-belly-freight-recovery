"""Independent state-level checks and common elapsed-time counterfactuals."""
from certify import prefix
from run import *
from collections import Counter


def check(job):
    group, g = job
    batch = g['id']
    folder = DATA/'panel'
    saved = json.loads((OUT/group/(batch+'.json')).read_text())
    if not saved['runs']:
        return dict(id=batch, status=saved['meta']['status'])
    net, held, meta = build(g,folder)
    volumes, _ = prefix(net,net.full)
    use = net.D @ net.A.T > 0
    cap = net.b @ use.T
    need = np.maximum(0,np.cumsum(net.d,axis=1)-.2*net.d.sum(axis=1)[:,None])
    eta = np.divide(need,cap,out=np.where(need>1e-10,np.inf,0.),where=cap>0).max(axis=1)
    checks = []
    for state,d in enumerate(net.d):
        ratio, limit = service(net,state)
        volume = ratio*d.sum()
        assert abs(volume-volumes[state])<1e-7
        if limit is None or np.isinf(limit):
            assert np.isinf(eta[state])
        else:
            assert abs(limit-eta[state])<1e-6
        checks.append([state,volume,volumes[state],limit,eta[state]])
    result = dict(id=batch, status=saved['runs']['robust']['status'], checks=checks, alternatives={})
    if group=='anchor':
        return result
    for key, data in [('nominal', net.select([0])),('robust',net)]:
        time = np.array([(v['time']-meta['at'])/1440 for v in meta['options']])
        charge = np.array([v['committed']/meta['ref'] for v in meta['options']])
        timed = replace(data,c=(time@net.A)/net.d[0].sum(),f=data.f-charge+.08*(charge>0))
        result['alternatives'][key+'_time'] = shrink(extensive(timed))
    for blocks in [5,20]:
        unit = net.d[0].sum()/blocks
        scaled = replace(net.select([0]),A=net.A/unit,K=net.K/unit,b=net.b[:1]/unit,h=net.h*unit)
        ans = extensive(scaled,discrete=True)
        if ans['z'] is not None:
            ans['z'][len(net.K):]*=unit
        result['alternatives']['modules'+str(blocks)] = shrink(ans)
    for ans in result['alternatives'].values():
        if ans['z'] is not None:
            ans['test']=score(held,meta,ans['z'])
    return result


if __name__=='__main__':
    import sys
    pilot='--pilot' in sys.argv
    work=[(group,g) for group in ['anchor','annual'] for _,key,g in tasks(group) if not pilot or key.startswith('01-')]
    with ProcessPoolExecutor(6) as pool:
        records=list(pool.map(check,work))
    save(OUT/'tables'/('checks_pilot.json' if pilot else 'checks.json'),records)
    print(Counter(r['status'] for r in records))
    print(sum(len(r.get('checks',[])) for r in records))
    for label in ['nominal_time','robust_time','modules5','modules20']:
        subset=[r for r in records if r.get('alternatives')]
        common=[r['alternatives'][label]['test'] for r in subset if r['status']=='optimal']
        print(label,Counter(r['alternatives'][label]['status'] for r in subset),
              sum(t['short']<1e-7 for t in common),sum(t['delivery'] for t in common),sum(t['kg'] for t in common))
