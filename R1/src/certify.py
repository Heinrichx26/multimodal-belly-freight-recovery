"""Independently check nested deadlines by cumulative capacity and test order ties."""
from run import *


def prefix(net,z):
    # Commodity acceptance sets grow with the deadline. Each movement uses one service.
    use=(net.D@net.A.T)>0
    assert np.all(np.diff(use.astype(int),axis=0)>=0)
    supply=np.minimum(net.b*z[:len(net.K)],z[len(net.K):])
    total=net.d.sum(1)
    cuts=total[:,None]-np.cumsum(net.d,axis=1)+supply@use.T
    return np.minimum(total,cuts.min(1)),cuts


def booking_choices(net, held, meta, base):
    priority = np.array([(v['time'] - meta['at']) / 1440 for v in meta['options']])
    choices = {}
    for sign, name in [(1, 'early'), (-1, 'late')]:
        ans = extensive(replace(net, f=net.f + sign * 1e-5 * priority))
        rec = shrink(ans)
        if ans['z'] is not None:
            cost = net.cost(ans['z']) + max(ans['flow'] @ net.c)
            rec.update(delta=cost - base['objective'], test=score(held, meta, ans['z']))
        choices[name] = rec
    return choices


def run_checks(job):
    group,g=job
    id=g['id']
    saved=json.loads((OUT/group/(id+'.json')).read_text())
    if not saved['runs']:
        return dict(id=id,status=saved['meta']['status'])
    net,held,meta=build(g,DATA/'panel')
    volumes,cuts=prefix(net,net.full)
    gap=abs(min(volumes/net.d.sum(1))-saved['ceiling'])
    assert gap<1e-7
    result=dict(id=id,status=saved['runs']['robust']['status'],error=gap,states=len(net.d),
                missing=max(0,max(.8*net.d.sum(1)-volumes)),critical=list(np.unravel_index(np.argmin(cuts/net.d.sum(1)[:,None]),cuts.shape)))
    for policy,ans in saved['runs'].items():
        if 'test' not in ans:
            continue
        z=np.array(ans['z'])
        maximum,_=prefix(held,z)
        result['error']=max(result['error'],abs(maximum[0]-ans['test']['maximum']))
        assert result['error']<1e-6
    if result['status']=='optimal':
        base=saved['runs']['robust']
        maximum,_=prefix(net,np.array(base['z']))
        assert min(maximum/net.d.sum(1))>=.8-1e-6
        if group=='annual':
            result.update(booking_choices(net, held, meta, base))
    return result


if __name__=='__main__':
    import sys
    pilot='--pilot' in sys.argv
    args=[(group,g) for group in ['anchor','annual'] for _,key,g in tasks(group) if not pilot or key.startswith('01-')]
    with ProcessPoolExecutor(7) as pool:
        rows=list(pool.map(run_checks,args))
    save(OUT/'tables'/('prefix_pilot.json' if pilot else 'prefix.json'),rows)
    print(len(rows),max(x.get('error',0) for x in rows))
    for key in ['early','late']:
        results=[x[key] for x in rows if key in x]
        print(key,len(results),max(abs(x['delta']) for x in results),sum(x['test']['delivery'] for x in results),sum(x['test']['short']<1e-7 for x in results))
