"""Schedule, loading and emission accounts for independent cancellation batches."""
from functools import lru_cache
from statistics import median
import csv
import pandas as pd
from model import *
from omega_recovery.emissions import air_cost_per_short_ton as air, road_cost_per_short_ton as road, OPENAP_FACTORS

VEHICLE = 1.298 + .0115*28/1000 + .0376*265/1000
TRUCK = VEHICLE/.1874758


@lru_cache(None)
def rates(folder):
    data=pd.read_csv(folder/'rates.csv.gz')
    return {(v.year,v.month,v.carrier,v.origin,v.dest):v for v in data.itertuples()}


@lru_cache(None)
def coords(folder):
    return {v.iata_code:np.radians([v.latitude_deg,v.longitude_deg]) for v in pd.read_csv(folder/'coords.csv').itertuples()}


def distance(location,a,b):
    if a not in location or b not in location:
        return INF
    x,y=location[a],location[b]
    return 7917.5226*math.asin(math.sqrt(np.sin((x[0]-y[0])/2)**2+np.cos(x[0])*np.cos(y[0])*np.sin((x[1]-y[1])/2)**2))


def continental(item):
    return not set([item['os'],item['ds']]) & {'AK','HI','PR','VI','GU','AS','MP','TT'}


def dedicated(miles):
    with OPENAP_FACTORS.open() as f:
        rows=list(csv.DictReader(f))
    nearest=min([float(x['distance_miles']) for x in rows],key=lambda d:abs(miles-d))
    return 3.16*median(float(x['base_fuel_kg']) for x in rows if float(x['distance_miles'])==nearest)


def states(d,K,classes,gd=1,gc=1,amp=.15):
    blocks=np.minimum(2,3*np.arange(len(d))//len(d))
    demands=list(dict.fromkeys(tuple(d*(1+amp*v[blocks])) for v in shock(3,gd,[1,-1])))
    supply=list(dict.fromkeys(tuple(K*(1-amp*v[classes])) for v in shock(3,gc,[1])))
    pairs=list(product(demands,supply))
    return np.asarray([v for v,_ in pairs]),np.asarray([v for _,v in pairs])


def build(g,folder,*,hours=24,handling=60,speed=50,delay=0,weight=220,fraction=.5,
          fee=1.,exclude='',gd=1,gc=1,amp=.15,emergency=False,pooled=False,
          evaluation_loading=None):
    table=rates(folder)
    items=g['items']
    m=g['month']
    def lookup(row,year):
        month=(pd.Timestamp('2025-01-01')+pd.Timedelta(minutes=row['release']-int(row['hhmm']==2400))).month
        return table.get((year,month,row['carrier'],row['origin'],row['dest']))
    def cap(rate, passenger_weight=weight, available=fraction):
        if not rate:
            return 0.
        return available*max(0.,(rate.payload-passenger_weight*rate.passengers-rate.freight-rate.mail)/2000/rate.legs)
    evaluation_loading = evaluation_loading or (weight, fraction)
    d=np.array([[a.tons if (a:=lookup(row,year)) else np.nan for row in items] for year in (2024,2025)])
    meta=dict(id=g['id'],n=len(items),known=np.isfinite(d).sum(1),quantity=np.nansum(d,axis=1),
              date=g['date'],lane=f"{g['origin']}-{g['dest']}",m=m,span=g['at']-items[0]['release'])
    if np.isnan(d[0]).any():
        return None,None,dict(**meta,status='missing_train')
    if d[0].sum()==0:
        return None,None,dict(**meta,status='zero_train')
    at=g['at']+delay
    deadline=np.array([row['release'] for row in items])+60*hours
    reference=air(items[0]['miles'])
    carriers={v['carrier'] for v in items}
    options=[]
    def option(mode,key,amount,actual,arrival,arrived,emission,committed,group,**extra):
        if amount<=0 or arrival>max(deadline) or mode==exclude:
            return
        if (exclude=='air' and mode in ['incumbent','partner','connect']) or (exclude=='cooperate' and group!=0 and mode!='truck'):
            return
        options.append(dict(mode=mode,key=key,K=amount,test=actual,time=arrival,actual_time=arrived,
                            kg=emission,committed=committed,group=group,**extra))
    for v in g['flights']:
        if v['release']<at+handling:
            continue
        alternative=v['dest']!=g['dest']
        miles=0
        if alternative:
            miles=distance(coords(folder),v['dest'],g['dest'])
            if miles>60 or not continental(v) or not continental(items[0]):
                continue
        extra=handling+60*1.18*miles/speed if alternative else 0
        arrival=v['release']+v['elapsed']+extra
        flown=not v['cancelled'] and not v['diverted'] and v['arr_delay'] is not None and v['dep_delay'] is not None
        ready=flown and v['release']+v['dep_delay']>=at+handling
        mode='connect' if alternative else ('incumbent' if v['carrier'] in carriers else 'partner')
        key=[v[t] for t in ('origin','dest','carrier','flight','release')]
        historical=lookup(v,2024)
        option(mode,key,cap(historical),cap(lookup(v,2025), *evaluation_loading) if ready else 0.,arrival,
               arrival+v['arr_delay'] if ready else INF,air(v['miles'])+(road(miles) if miles else 0),
               0.,['incumbent','partner','connect'].index(mode),miles=v['miles'],ground=miles,
               load=historical.passengers/historical.seats if historical else 0.)
    miles=items[0]['miles']
    driving=1.18*miles/speed
    if continental(items[0]) and driving<=11:
        arrival=at+handling+60*driving
        for j in range(max(1,math.ceil(d[0].sum()*(1+amp)/TRUCK))):
            option('truck',['truck',j],TRUCK,TRUCK,arrival,arrival,road(miles) if pooled else 0.,
                   0. if pooled else VEHICLE*1.18*miles,2,miles=miles,load=0.)
    if emergency:
        arrival=at+3*handling+median(v['elapsed'] for v in items)
        payload=median(a.payload/a.legs/2000 for v in items if (a:=lookup(v,2024)))
        option('charter',['charter'],payload,payload,arrival,arrival,air(miles),dedicated(miles),2,miles=miles,load=0.)
    if not options:
        return None,None,dict(**meta,status='no_route')
    K=np.array([v['K'] for v in options])
    cat=np.array([v['group'] for v in options],int)
    demand,capacity=states(d[0],K,cat,gd,gc,amp)
    idx,resource=np.where(deadline[:,None]>=np.array([v['time'] for v in options]))
    D=np.eye(len(items))[idx].T
    A=np.eye(len(options))[resource].T
    intensity=np.array([v['kg'] for v in options])
    committed=np.array([v['committed'] for v in options])
    scale=reference*d[0].sum()
    fixed=fee*(.01+.005*cat)+committed/scale
    marginal=np.full(len(K),fee*.05/d[0].sum())
    net=Network(D,A,intensity[resource]/scale,K,fixed,marginal,demand,capacity)
    mask=np.array([options[r]['actual_time']<=deadline[i] for i,r in zip(idx,resource)])
    held=replace(net.paths(mask),d=d[1:2],b=np.array([[v['test'] for v in options]]))
    meta.update(ref=scale,options=options,deadline=deadline,at=at,paths=len(idx),states=len(demand),resources=len(K),
                status='ready' if np.isfinite(d[1]).all() else 'missing_test')
    assert np.all([options[r]['time']<=deadline[i] for i,r in zip(idx,resource)])
    return net,held,meta


def score(net,meta,z,s=0,rho=.8):
    total=net.d[s].sum()
    cap=dispatch(net,s,z,maximum=True)
    assert cap['status']=='optimal'
    served=-cap['objective']
    rate=min(rho,served/total) if total else 0.
    sol=dispatch(net,s,z,rate)
    assert sol['status']=='optimal',sol
    x=sol['x']
    options=meta['options']
    used=net.A@x
    r=len(used)
    residual=max(max(used-np.minimum(z[r:],net.b[s]*z[:r])),max(net.D@x-net.d[s]),rate*total-x.sum())
    assert residual<1e-6
    ledger={}
    for j,v in enumerate(options):
        mode=v['mode']
        for key,amount in [('kg',v['kg']*used[j]+v['committed']*z[j]),('tons',used[j]),('open',z[j]),('q',z[r+j])]:
            ledger[mode+'_'+key]=ledger.get(mode+'_'+key,0.)+amount
    fixed=sum(v['committed']*z[j] for j,v in enumerate(options))
    kg=net.c@x*meta['ref']+fixed
    assert abs(kg-sum(value for key,value in ledger.items() if key.endswith('_kg')))<1e-5
    return dict(demand=total,delivery=x.sum(),maximum=served,short=max(0.,rho*total-served),kg=kg,
                intensity=kg/x.sum() if x.sum()>1e-8 else None,volume=net.D@x,used=used,residual=residual,
                activation=net.f@z[:r]-fixed/meta['ref'],reservation=net.h@z[r:],fixed=fixed,**ledger)
