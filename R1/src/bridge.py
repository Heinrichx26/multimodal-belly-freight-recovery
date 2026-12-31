"""Controlled changes in service network and accounting on the original monthly batches."""
from run import *


def compare(g):
    folder=DATA/'panel'
    key=g['id']
    ans={}
    reduced=dict(g,items=g['items'][:4])
    base=json.loads((OUT/'anchor'/(key+'.json')).read_text())
    for name,batch,setting in [('four',reduced,{'pooled':True}),('complete',g,{'pooled':True}),
                               ('truck',g,{}),('airlift',g,{'emergency':True})]:
        net,held,meta=build(batch,folder,**setting)
        sol=extensive(net)
        if name=='truck':
            assert abs(sol['objective']-base['runs']['robust']['objective'])<1e-6
        trial=shrink(sol)
        if sol['z'] is not None:
            z=sol['z']
            costs=np.array([dispatch(net,s,z)['objective'] for s in range(len(net.d))])
            s=int(np.argmax(costs))
            trial['planned']=score(net,meta,z,s)
            trial['test']=score(held,meta,z)
            trial['nominal_ratio']=trial['planned']['kg']/(net.d[0].sum()*.8)
        ans[name]=trial
    # Full knowledge of the actual paths and usable space at preparation, normalized as at booking.
    net,held,meta=build(g,folder)
    if len(held.c):
        sol=extensive(held)
        ans['advance']=shrink(sol)
        if sol['z'] is not None:
            ans['advance']['test']=score(held,meta,sol['z'])
    else:
        ans['advance']=dict(status='no_route')
    save(OUT/'bridge'/(key+'.json'),ans)
    return key,[value['status'] for value in ans.values()]


if __name__=='__main__':
    import sys
    inputs=[g for _,key,g in tasks('anchor') if not (OUT/'bridge'/(key+'.json')).exists()]
    if '--pilot' in sys.argv:
        inputs=[g for g in inputs if g['month'] in [1,10]]
    with ProcessPoolExecutor(5) as pool:
        for outcome in pool.map(compare,inputs):
            print(outcome,flush=True)
