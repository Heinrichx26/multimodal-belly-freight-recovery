"""Check a second departure against extra space on the original movements."""
import argparse
import json
from time import perf_counter
from run import (build, score, extensive, DATA, OUT, Solver, replace, np, save,
                 ProcessPoolExecutor, psutil, tasks)
from certify import prefix


def calendar():
    for f in sorted((DATA/'validation').glob('[01][0-9].json')):
        yield from json.loads(f.read_text())


def exposure(net, meta, z):
    """For every joint state drop the largest eligible passenger booking per prefix."""
    eligible = net.D @ net.A.T
    assert (np.diff(eligible, axis=0) >= 0).all() and (net.A.sum(0) == 1).all()
    planes = np.array([o['mode'] != 'truck' for o in meta['options']])
    u, q = np.split(z, 2)
    usable = np.minimum(net.b * u, q)
    lost = np.max(usable[:, None, :] * eligible * planes, axis=2)
    total = net.d.sum(1)
    bound = total[:, None] - net.d.cumsum(1) + usable @ eligible.T - lost
    worst = np.min(bound, axis=1)
    return float(min(1., np.min(worst/total))), float(max(0., np.max(.8*total-worst)))


def independent_loss_check(net, meta, z):
    """Explicit cancellation enumeration, including the no-cancellation case."""
    worst = 0.
    for r in [-1] + [j for j,o in enumerate(meta['options']) if o['mode']!='truck']:
        trial = z.copy()
        if r>=0:
            trial[r] = 0.
        served, _ = prefix(net, trial)
        worst = max(worst, np.max(.8*net.d.sum(1)-served))
    assert abs(worst - exposure(net,meta,z)[1]) < 1e-7


def add_reserve(net, meta, base, priority):
    """Minimize total preparation cost with the original bookings as lower bounds."""
    # Express q and the usable capacity in units of the nominal batch size.
    scale = net.d[0].sum()
    unit, booked = np.split(base, 2)
    physical = np.unique(net.b, axis=0) / scale
    eligible = net.D @ net.A.T
    required = np.max(net.d.cumsum(1) - .2*net.d.sum(1,keepdims=True), axis=0) / scale
    n = len(net.K)
    size = (2 + len(physical)) * n
    initial = np.r_[np.rint(unit), np.maximum(booked,0)/scale, np.zeros(size-2*n)]
    prices = np.r_[net.f,net.h*scale,np.zeros(size-2*n)]
    rows = []
    rhs = []
    def limits(block, upper):
        rows.append(block)
        rhs.append(upper)
    link = np.zeros((n,size))
    link[:,:n] = -np.diag(net.K/scale)
    link[:,n:2*n] = np.eye(n)
    limits(link,np.zeros(n))
    aircraft = [r for r,o in enumerate(meta['options']) if o['mode']!='truck']
    for i, b in enumerate(physical):
        start = (2+i)*n
        supply = np.zeros((n,size))
        supply[:,start:start+n] = np.eye(n)
        supply[:,:n] = -np.diag(b)
        limits(supply,np.zeros(n))
        reserve = np.zeros((n,size))
        reserve[:,start:start+n] = np.eye(n)
        reserve[:,n:2*n] = -np.eye(n)
        limits(reserve,np.zeros(n))
        for lost in aircraft or [None]:
            cover = np.zeros((len(required),size))
            cover[:,start:start+n] = -eligible
            if lost is not None:
                cover[:,start+lost] = 0.
            limits(cover,-required)
    engine = Solver(prices,np.vstack(rows),np.concatenate(rhs),binary=n,lower=initial)
    result = engine.solve()
    rec = dict(status=result['status'],value=result['objective'])
    if result['status']!='optimal':
        return rec
    # Apply the arrival preference only on the minimum-cost face.
    engine.add(prices[None], [result['objective']+1e-9])
    indices = np.arange(size,dtype=np.int32)
    engine.m.changeColsCost(size,indices,np.r_[priority,np.zeros(size-n)])
    choice = engine.solve()
    rec['selection'] = choice['status']
    selected = choice if choice['status']=='optimal' else result
    z = selected['x'][:2*n].copy()
    z[n:] *= scale
    # A scaled mixed-integer solution can lie just outside the dispatch LP bounds.
    if min(z[n:]) < -1e-9 or max(z[n:]-net.K*z[:n]) > 1e-9:
        projected = np.clip(z[n:], np.maximum(0.,booked), net.K*np.rint(z[:n]))
        rec['projection'] = max(abs(projected-z[n:]))
        assert rec['projection'] < 1e-7
        z[n:] = projected
    rec.update(z=z,error=abs(net.cost(z)-rec['value']))
    assert rec['error'] < 1e-6 and min(z-base) >= -1e-6
    return rec


def top_up(net, z, allowance, priority):
    """Spend the same increment on the already activated services, in preference order."""
    boosted = z.copy()
    u, q = np.split(boosted,2)
    for j in np.argsort(priority,kind='stable'):
        if u[j]>.5:
            extra = min(max(0., net.K[j]-q[j]),max(0., allowance/net.h[j]))
            q[j] += extra
            allowance -= net.h[j]*extra
    assert allowance >= -1e-6
    return boosted


def measure(net,held,meta,z):
    metrics = score(held,meta,z)
    limit, missing = exposure(net,meta,z)
    units, q = np.split(z,2)
    assert max(q-net.K*units)<1e-6 and abs(units-np.rint(units)).max()<1e-6
    served, _ = prefix(held,z)
    assert abs(served[0]-metrics['maximum'])<1e-6
    rec = {k:metrics[k] for k in ('delivery','demand','short','kg','fixed','residual')}
    rec.update(z=z,charge=metrics['activation']+metrics['reservation'],prep=net.cost(z),
               openings=round(sum(units)),quantity=sum(q),protected=limit,worst=missing)
    return rec


def select_booking(data, priority, optimum):
    trial = extensive(replace(data,f=data.f+1e-5*priority))
    if trial['status']!='optimal':
        return dict(status=trial['status'])
    cost = data.cost(trial['z'])+max(trial['flow']@data.c)
    error = abs(cost-optimum)
    if error>1e-7:
        trial = extensive(data, tie=(priority,optimum))
        if trial['status']!='optimal':
            return dict(status=trial['status'],perturbed_error=error)
        cost = data.cost(trial['z'])+max(trial['flow']@data.c)
    assert abs(cost-optimum)<1e-7
    return dict(status='optimal',z=trial['z'],perturbed_error=error,error=abs(cost-optimum))


def evaluate(group):
    key = group['id']
    path = OUT/'reserve'/(key+'.json')
    if path.exists():
        return json.loads(path.read_text())['status']
    start = perf_counter()
    net, held, meta = build(group,DATA/'panel')
    rec = dict(id=key,month=group['month'],date=group['date'],lane=meta['lane'],n=meta['n'],
               status=meta['status'],estimates=meta['quantity'],runs={},decisions={})
    def finish():
        rec['seconds'] = perf_counter()-start
        save(path,rec)
        return rec['status']
    if rec['status']=='missing_test' or meta['quantity'][1]<=1e-10:
        if rec['status']!='missing_test':
            rec['status']='zero_evaluation'
        return finish()
    if net is None:
        assert rec['status']=='no_route'
        rec['ceiling']=0.
    else:
        rec['ceiling']=min(prefix(net,net.full)[0]/net.d.sum(1))
    if rec['ceiling']<.8-1e-7:
        if net is not None:
            rec['status']='below_target'
        longer, test, options = build(group,DATA/'panel',hours=48)
        rec['ceiling48']=0. if longer is None else min(prefix(longer,longer.full)[0]/longer.d.sum(1))
        if longer is not None and rec['ceiling48']>=.8-1e-7:
            plan=extensive(longer)
            rec['runs']['window48']=plan['status']
            if plan['status']=='optimal':
                rec['extension']=measure(longer,test,options,plan['z'])
        return finish()
    rec['loss_ceiling'],_ = exposure(net,meta,net.full)
    rec['states']=len(net.d)
    rec['resources']=len(net.K)
    times=np.array([(v['time']-meta['at'])/1440 for v in meta['options']])
    existing = not key.startswith('v')
    if existing:
        first = json.loads((OUT/'matched'/path.name).read_text())
        second = next(v for v in json.loads((OUT/'tables/prefix.json').read_text()) if v['id']==key)
    else:
        models={'nominal':net.select([0]),'robust':net}
        values={}
        for name, model in models.items():
            solved=extensive(model)
            rec['runs'][name]=solved['status']
            if solved['status']!='optimal':
                rec['status']='primary_'+solved['status']
                return finish()
            values[name]=solved['objective']
        rec['values']=values
    for label, direction in [('early',1),('late',-1)]:
        priority=direction*times
        choices=rec['decisions'][label]={}
        if existing:
            choices['nominal']=dict(z=np.array(first[label]['z']),status='optimal')
            choices['robust']=dict(z=np.array(second[label]['z']),status='optimal')
        else:
            for name,model in models.items():
                decision=select_booking(model,priority,values[name])
                choices[name]=decision
                rec['runs'][label+'_'+name]=decision['status']
                if decision['status']!='optimal':
                    rec['status']='preference_'+decision['status']
                    return finish()
        for name in ('nominal','robust'):
            item=choices[name]
            item.update(measure(net,held,meta,item['z']))
        base=choices['robust']['z']
        assert np.min(prefix(net,base)[0]-.8*net.d.sum(1))>=-1e-6
        backup=add_reserve(net,meta,base,priority)
        choices['backup']=backup
        rec['runs'][label+'_backup']=backup['status']
        if backup['status']=='infeasible':
            assert rec['loss_ceiling']<.8+1e-7
            continue
        if backup['status']!='optimal':
            rec['status']='backup_'+backup['status']
            return finish()
        rec['runs'][label+'_choice']=backup['selection']
        independent_loss_check(net,meta,backup['z'])
        backup.update(measure(net,held,meta,backup['z']))
        assert backup['worst']<1e-6
        limit=backup['prep']-net.cost(base)
        top=top_up(net,base,limit,priority)
        choices['top']=measure(net,held,meta,top)
        assert choices['top']['short']<=choices['robust']['short']+1e-6
        assert backup['short']<=choices['robust']['short']+1e-6
    rec['status']='paired'
    return finish()


def record_batch(group):
    try:
        return evaluate(group)
    except Exception as error:
        import traceback
        from time import time_ns
        key = group['id']
        trace = traceback.format_exc().replace(str(OUT.parent),'project')
        save(OUT/'reserve'/('error-'+key+'-'+str(time_ns())+'.json'),
             dict(id=key,status='interrupted',trace=trace))
        print(key, type(error).__name__, str(error)[:160], flush=True)
        return 'interrupted'


if __name__=='__main__':
    from collections import Counter
    args=argparse.ArgumentParser()
    args.add_argument('--pilot',action='store_true')
    args.add_argument('--workers',type=int,default=5)
    options=args.parse_args()
    batches=[g for _,key,g in tasks('annual') if json.loads((OUT/'annual'/(key+'.json')).read_text())['runs']]
    if options.pilot:
        selected=[g for g in batches if g['id'] in {'01-01','01-02','01-07','04-03','06-09'}]
        selected+=json.loads((DATA/'validation/pilot.json').read_text())
    else:
        selected=batches+list(calendar())
    workers=max(1,min(options.workers,psutil.cpu_count(logical=False)-1,int(psutil.virtual_memory().available/2e9)))
    results=Counter()
    with ProcessPoolExecutor(workers) as pool:
        for i,status in enumerate(pool.map(record_batch,selected),1):
            results[status]+=1
            if options.pilot or i%100==0:
                print(i,selected[i-1]['id'],status,flush=True)
    print(results)
    if results['interrupted']:
        raise SystemExit(1)
