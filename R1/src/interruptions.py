"""Additional diagnostic after inspecting the low elasticities of the initial stress design."""
from run import *


def outage(g):
    net,held,meta=build(g,DATA/'panel')
    options=meta['options']
    R=len(options)
    data=dict(id=g['id'],variants={})
    # Enumerate loss of one passenger departure (the truck remains physically available).
    affected=[i for i,v in enumerate(options) if v['mode']!='truck']
    b=np.tile(net.K,(1+len(affected),1))
    for s,j in enumerate(affected,1):
        b[s,j]=0
    loss=replace(net,d=np.tile(net.d[0],(len(b),1)),b=b)
    original=json.loads((OUT/'anchor'/(g['id']+'.json')).read_text())['runs']
    for key in ['robust','nominal']:
        data[key+'_short']=diagnose(loss,meta,{'z':np.array(original[key]['z'])})
    # Enumerate losses and compare joint and demand-only uncertainty at one-quarter supply.
    for key,variant in [('outage',loss),('uniform',replace(net,b=net.b*.25)),('no_loss',replace(net,b=np.tile(net.K*.25,(len(net.d),1))))]:
        ans=extensive(variant)
        rec=data['variants'][key]=shrink(ans)
        rec['states']=len(variant.d)
        rec['ceiling']=min(service(variant,s)[0] for s in range(len(variant.d)))
        z=ans['z']
        if z is not None:
            rec['score']=score(held,meta,z)
            rec['prep']=net.cost(z)
            rec['planned']=score(variant,meta,z)
            rec['flows']=ans['flow']
    # Select early/late alternatives on the original optimal face without using realized times.
    limit=original['robust']['objective']
    for sign in [1,-1]:
        # Reoptimize a lexicographic perturbation of activation time; check original optimality independently.
        priority=np.array([(v['time']-meta['at'])/1440 for v in options])
        perturbed=replace(net,f=net.f+sign*1e-5*priority)
        ans=extensive(perturbed)
        z=ans['z']
        assert z is not None
        estimate=net.cost(z)+max(ans['flow']@net.c)
        rec=data['variants']['early' if sign>0 else 'late']=shrink(ans)
        rec.update(original=estimate,optimal_tie=abs(estimate-limit)<1e-7,score=score(held,meta,z))
    save(OUT/'outage'/(g['id']+'.json'),data)
    return g['id'],[(k,v['status'],round(v.get('objective',0),5)) for k,v in data['variants'].items()]


if __name__=='__main__':
    import sys
    jobs=[job[2] for job in tasks('anchor') if not (OUT/'outage'/(job[1]+'.json')).exists()]
    if '--pilot' in sys.argv:
        jobs=[g for g in jobs if g['month'] in [1,9]]
    with ProcessPoolExecutor(5) as pool:
        for line in pool.map(outage,jobs):
            print(line,flush=True)
