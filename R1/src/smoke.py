from itertools import product
from model import *
from omega_recovery.types import TimeArc,TimeNode,Demand,Resource,NetworkInstance,Path as Route


def small(original):
    a,b=TimeNode('O',0),TimeNode('D',2)
    quantity = [Demand(str(i),'O','D',0,3,2.,.5) for i in range(3)]
    supply = [Resource(mode,3.5,fixed_cost_per_unit=fee,capacity_deviation=.5)
              for mode,fee in [('air',.3),('road',.6)]]
    arcs = [TimeArc(str(j),a,b,mode,price,{mode:1}) for j,(mode,price) in
            enumerate([('air',1.),('road',1.5),('air',1.2)] if original else
                      [('air',1.+j/10) if j%2==0 else ('road',1.5+j/10) for j in range(12)])]
    paths = [Route(f'{d.demand_id}-{t.arc_id}',d.demand_id,(t.arc_id,),0,2,t.cost_per_unit,t.resource_usage)
             for d in quantity for t in arcs]
    net = matrices(NetworkInstance((a,b),tuple(arcs),tuple(quantity),tuple(supply),tuple(paths)),signed=not original)
    return net if original else replace(net.select([0,4,8]),h=np.array([.07,.02]))


def verify(net,rho):
    pair,cert = reduce_paths(net)
    tight,cert2 = reduce_paths(net,True)
    direct = extensive(net,rho)
    arms=[extensive(tight,rho),decompose(pair,rho),decompose(tight,rho,strengthen=True)]
    enum = min(extensive(net,rho,fixed=u)['objective'] for u in product([0,1],repeat=2))
    assert all(a['status']==direct['status'] for a in arms), (direct,arms)
    if direct['status']=='optimal':
        assert abs(enum-direct['objective'])<1e-6
        assert max(abs(a['objective']-enum) for a in arms)<1e-6
        assert max(abs(a['bound']-enum) for a in arms)<1e-6
    else:
        assert direct['status']=='infeasible' and enum==INF
    return dict(rho=rho,paths=len(net.c),reduced=len(tight.c),states=len(net.d),status=direct['status'],
                objective=enum,residual=direct['residual'],trace=arms[1]['trace'])


if __name__ == '__main__':
    results=[]
    for original in [False, True]:
        net=small(original)
        tight = replace(net,b=net.b*.85)
        ceiling=min(service(tight,s)[0] for s in range(len(net.d)))
        for rho in [.8,ceiling,min(1.,ceiling+.01)]:
            results.append(verify(net if rho==.8 else tight,rho))
        assert results[-1]['status']=='infeasible'
        assert results[-2]['status']=='optimal'
        results.append(verify(replace(net,f=net.f*0,h=net.h*0),.8))
        costs=[verify(net.select([0]),.8)['objective'],results[-4]['objective']]
        assert costs[0]<=costs[1]
        if original:
            assert np.allclose(costs,[6.35,7.2])
        print(original,ceiling,costs)
    proxy=Network(np.ones((1,3)),np.array([[2.,0.,1.],[0.,2.,1.]]),np.array([1.,1.,1.1]),
                  np.ones(2),np.ones(2),np.ones(2),np.ones((1,1)),np.ones((1,2)))
    assert len(reduce_paths(proxy,True)[0].c)==2
    assert len(reduce_paths(proxy)[0].c)==3
    save(OUT/'smoke'/'math.json',results)
    print([(v['states'],v['status'],v['objective']) for v in results])
