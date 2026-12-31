"""Seven structural comparisons and independent counterfactuals."""
from aviation import *


@lru_cache(None)
def training(folder):
    t=pd.read_csv(folder/'rates.csv.gz').query('year==2024 and month<=6').copy()
    key=['carrier','origin','dest']
    t=t.sort_values(key+['month'])
    prev=t.groupby(key)[['tons','cap','month']].shift(1)
    good=(prev.month==t.month-1)&(prev.tons>0)&(prev.cap>0)
    return np.column_stack(((t.tons/prev.tons-1)[good],(1-t.cap/prev.cap)[good]))


def learn(folder):
    pairs=training(folder)
    return [np.mean(pairs[:,0]<-.15),np.mean(pairs[:,0]>.15),np.mean(pairs[:,1]>.15)]


def zheng(net,meta,folder):
    unit=net.d[0].sum()/10
    modular=replace(net.select([0]),A=net.A/unit,K=net.K/unit,b=net.b[:1]/unit,h=net.h*unit)
    # One reservation module covers one tenth of expected displaced cargo.
    return modular,dict(discrete=True),unit


def lee(net,meta,folder):
    return net,dict(weights=np.full(len(net.d),1/len(net.d))),1.


def zhang(net,meta,folder):
    up,loss=np.clip(np.median(training(folder),axis=0),-.15,.15)
    point=replace(net.select([0]),d=net.d[:1]*(1+up),b=net.b[:1]*min(1.,1-loss)*.85)
    return point,{},1.


def filom(net,meta,folder):
    down,up,loss=learn(folder)
    sign=np.sign((net.d-net.d[0]).sum(1))
    adverse=np.any(net.b<net.K,axis=1)
    labels=list(zip(sign,adverse))
    raw=np.array([(up if a>0 else down if a<0 else 1-down-up)*(loss if b else 1-loss)/labels.count((a,b))
                  for a,b in labels])
    return net,dict(weights=raw/raw.sum()),1.


def zhou(net,meta,folder):
    # Protect jointly against all represented capacity loss patterns at the point forecast.
    return net.select(np.all(net.d==net.d[0],axis=1)),{},1.


def ding(net,meta,folder):
    load=np.array([v['load'] for v in meta['options']])
    return replace(net.select([0]),b=net.b[:1]*(1-.15*load)),{},1.


def zhu(net,meta,folder):
    # Reserve the whole residual block on each selected flight.
    return replace(net.select([0]),f=net.f+net.K*net.h,h=net.h*0),{},1.


METHODS=[zheng,lee,zhang,filom,zhou,ding,zhu]


def fit(method,net,meta,folder,operational):
    data,params,unit=method(net,meta,folder)
    if operational:
        # A common normalized time objective for the service-oriented experiments.
        time=np.array([(v['time']-meta['at'])/1440 for v in meta['options']])
        charge=np.array([v['committed']/meta['ref'] for v in meta['options']])
        data=replace(data,c=(time@net.A)/net.d[0].sum(),f=data.f-charge+.08*(charge>0))
    ans=extensive(data,**params)
    if ans['z'] is not None:
        z=ans['z']
        r=len(net.K)
        z[r:]*=unit
        if method==zhu:
            z[r:]=net.K*z[:r]
        assert max(z[r:]-net.K*z[:r])<1e-5
    return ans


def sequential(net,s,z,reverse=False):
    d=net.d[s]
    p=len(net.c)
    residual=np.minimum(net.b[s]*z[:len(net.K)],z[len(net.K):])
    x=np.zeros(p)
    order=range(len(d)-1,-1,-1) if reverse else range(len(d))
    for i in order:
        for j in np.argsort(net.c,kind='stable'):
            if net.D[i,j]==0:
                continue
            left=min(d[i]-net.D[i]@x,.8*d.sum()-x.sum())
            idx=net.A[:,j]>0
            x[j]=max(0.,min(left,min(residual[idx]/net.A[idx,j])))
            residual-=x[j]*net.A[:,j]
    return dict(delivery=x.sum(),short=max(0.,.8*d.sum()-x.sum()),cost=x@net.c,volume=net.D@x)


def remove_capacity(net,rho=.8):
    unconstrained=replace(net,A=np.zeros_like(net.A))
    return extensive(unconstrained,rho)


def diagnose(net,meta,ans):
    if ans['z'] is None:
        return None
    z=ans['z']
    metrics=[]
    for s,d in enumerate(net.d):
        sol=dispatch(net,s,z,maximum=True)
        assert sol['status']=='optimal'
        metrics.append(max(0.,.8*d.sum()+sol['objective']))
    return max(metrics)


def fairness(net,s,z,sol):
    d=net.d[s]
    best=dispatch(net,s,z,fixed_cost=sol['objective'],fairness=True)
    assert best['status']=='optimal'
    x=sol['x']
    rows=[]
    for i in np.flatnonzero(d>0):
        # Bound individual delivery over the same dispatch-optimal face.
        mat=np.vstack((net.D,net.A,-np.ones(len(x)),net.c))
        cap=np.minimum(net.b[s]*z[:len(net.K)],z[len(net.K):])
        rhs=np.r_[d,cap,-.8*d.sum(),sol['objective']+1e-8]
        ends=[]
        for sign in [1,-1]:
            edge=Solver(sign*net.D[i],mat,rhs).solve()
            assert edge['status']=='optimal'
            ends.append(sign*edge['objective']/d[i])
        rows.append([int(i),d[i],net.D[i]@x/d[i],*ends,net.D[i]@best['x'][:-1]/d[i]])
    return dict(minimum=best['x'][-1],items=rows)


def shrink(ans):
    return {k:v for k,v in ans.items() if k!='flow'}


def experiment(g,folder,detail=False,smoke=False):
    net,held,meta=build(g,folder)
    result=dict(meta=meta,runs={})
    if net is None:
        return result
    ready=meta['status']=='ready'
    def record(label,ans):
        run=shrink(ans)
        if ans['z'] is not None and ready:
            run['test']=score(held,meta,ans['z'])
        result['runs'][label]=run
        return run
    full=extensive(net)
    primary=record('robust',full)
    nominal=record('nominal',extensive(net.select([0])))
    nominal['stress_short']=diagnose(net,meta,nominal)
    ceiling=np.array([service(net,s) for s in range(len(net.d))])
    result['ceiling']=ceiling[:,0].min()
    result['eta']=ceiling[:,1].max()
    if result['ceiling']<.8-1e-6:
        assert full['status']=='infeasible'
    if smoke or not detail:
        for method in METHODS:
            for service_cost in (False,True):
                record(method.__name__+('_time' if service_cost else ''),fit(method,net,meta,folder,service_cost))
    if full['z'] is not None:
        z=full['z']
        answers=[dispatch(net,s,z) for s in range(len(net.d))]
        assert all(a['status']=='optimal' for a in answers)
        s=int(np.argmax([a['objective'] for a in answers]))
        primary['worst']=s
        primary['stress']=score(net,meta,z,s)
        primary['fair']=fairness(net,s,z,answers[s])
        primary['sequence']=[sequential(net,s,z,rev) for rev in (False,True)]
        assert abs(net.cost(z)+answers[s]['objective']-full['objective'])<1e-5
        if ready:
            primary['out_sequence']=[sequential(held,0,z,rev) for rev in (False,True)]
    if detail:
        additional(result,g,net,meta,folder,smoke)
    return result


def additional(result,g,net,meta,folder,smoke):
    details=result['detail']={}
    full=result['runs']['robust']
    base=full['objective']
    def apply(key,test,**kwargs):
        ans=extensive(test,**kwargs)
        saved=details[key]=shrink(ans)
        saved['states']=len(test.d)
        if ans['z'] is not None:
            saved['prep']=test.cost(ans['z'])
            saved['count']=ans['z'][:len(test.K)].sum()
            saved['protected']=ans['z'][len(test.K):].sum()
            saved['volume']=ans['flow'].sum(axis=1)
        return ans
    apply('repeat',net)
    for j in range(2):
        ans=details['benders'+str(j)]=decompose(net)
        if ans['status']==full['status']=='optimal':
            assert abs(ans['objective']-base)<1e-5
    apply('static',net,static=True)
    apply('floor50',net,floor=.5)
    apply('floor80',net,floor=.8)
    for s in range(len(net.d)):
        apply('informed'+str(s),net.select([s]))
    for key,options in [('independent',dict(relax_shared=True)),('absent',{})]:
        ans=apply(key,net,**options) if options else remove_capacity(net)
        details[key]=shrink(ans)
        if ans['z'] is not None:
            capacity=np.minimum(net.b*ans['z'][:len(net.K)],ans['z'][len(net.K):])
            details[key]['excess']=np.maximum(ans['flow']@net.A.T-capacity,0).sum(1).max()
            details[key]['short']=diagnose(net,meta,ans)
    if math.isfinite(base):
        prep=net.cost(full['z'])
        for factor in [.8,1.,1.2]:
            apply('budget'+str(factor),net,budget=prep*factor)
    for rho in [.6,.9,1.]:
        apply('rho'+str(rho),net,rho=rho)
    for name,setting in [('fee0',dict(fee=0)),('fee5',dict(fee=5)),('early',dict(handling=30)),
                         ('late',dict(handling=120)),('lag',dict(delay=120)),('slow',dict(speed=40)),
                         ('fast',dict(speed=60)),('shared',dict(pooled=True)),('dedicated',dict(emergency=True)),
                         ('shock05',dict(amp=.05)),('shock30',dict(amp=.30))]:
        variant,_,extra=build(g,folder,**setting)
        if variant:
            apply(name,variant)
        else:
            details[name]=dict(status=extra['status'])
    free=replace(net,f=net.f*0,h=net.h*0)
    apply('free',free)
    apply('all',free,fixed=free.full)
    for window in [24,48]:
        for exclude in ['','truck','air','partner','connect','cooperate','incumbent']:
            if not exclude and window==24:
                continue
            key=str(window)+exclude
            variant,_,extra=build(g,folder,hours=window,exclude=exclude)
            if variant:
                answer=apply(key,variant)
                details[key]['ceiling']=min(service(variant,s)[0] for s in range(len(variant.d)))
                if answer['z'] is not None:
                    r=len(variant.K)
                    s=int(np.argmax(answer['flow']@variant.c))
                    details[key]['dispatch']=score(variant,extra,answer['z'],s)
            else:
                details[key]=dict(status=extra['status'],ceiling=0.)
    for weight,fraction in product([190,220,250],[.25,.5,.75]):
        key=f'load{weight}-{fraction}'
        variant,_,extra=build(g,folder,weight=weight,fraction=fraction)
        if variant:
            apply(key,variant)
            details[key]['ceiling']=min(service(variant,s)[0] for s in range(len(variant.d)))
        else:
            details[key]=dict(status=extra['status'],ceiling=0.)
    for gd,gc in [(0,0),(1,0),(0,1),(2,0),(0,2),(3,0),(0,3),(2,2),(3,3)]:
        key=f'stress{gd}{gc}'
        variant=build(g,folder,gd=gd,gc=gc)[0]
        apply(key,variant)
    # Preserve paired changes and use a fixed permutation for independent rematching.
    if len(training(folder)):
        rng=np.random.default_rng(2165)
        residual=training(folder)[rng.choice(len(training(folder)),size=12,replace=False)]
        for name,loss in [('pairs',residual[:,1]),('shuffle',rng.permutation(residual[:,1]))]:
            variant=replace(net,d=net.d[0]*(1+residual[:,0,None]),b=net.K*(1-np.maximum(0.,loss[:,None])))
            apply(name,variant)
    # Uniform loss on the entire service bundle. Include both sides of the feasibility boundary.
    margin=result['eta']
    for eta in [1.,.85,.5,.25,margin-.001,margin,margin+.001]:
        if not 0<eta<=1:
            continue
        key=f'eta{eta:.8f}'
        test=replace(net,b=net.b*eta)
        ans=apply(key,test)
        if ans['z'] is not None:
            costs=[]
            for s in range(len(test.d)):
                sol=dispatch(test,s,ans['z'])
                if sol['x'] is None:
                    continue
                used=test.A@sol['x']
                slack=test.b[s]*ans['z'][:len(test.K)]-used
                dual=-sol['dual'][len(test.d[0]):-1]
                costs.append(dict(state=s,value=sol['objective'],used=used,slack=slack,dual=dual))
            details[key]['dispatch']=costs
    if full['z'] is not None:
        z=full['z']
        rows=[]
        for s,d in enumerate(net.d):
            ans=dispatch(net,s,z)
            nom=dispatch(replace(net,d=np.broadcast_to(net.d[0],net.d.shape)),s,z)
            rows.append(dict(state=s,d=d,b=net.b[s],cost=ans['objective'],x=ans['x'],
                             demand_shadow=ans['dual'][:len(d)],target_shadow=-ans['dual'][-1],
                             same_supply_nominal=nom['objective']))
        result['flows']=rows
