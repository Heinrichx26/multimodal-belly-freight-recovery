"""Build all reporting tables from archived solutions. No solver dependency."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
TABLES=OUT/'tables'


def records(group):
    return [json.loads(p.read_text(encoding='utf8')) for p in sorted((OUT/group).glob('*.json'))]


def scalar(row):
    return {k:v for k,v in row.items() if not isinstance(v,(list,dict))}


def table(name,rows):
    data=pd.DataFrame(rows)
    data.to_csv(TABLES/(name+'.csv'),index=False)
    return data


def synthetic():
    rows=[]
    for group in ['medium','scale']:
        for item in records(group):
            family,n,horizon,seed,scale,fee,sample=item['job']
            for label,run in item['runs'].items():
                meta=item[label[2:]]
                rows.append(dict(group=group,family=family,n=n,seed=seed,horizon=horizon,fee=fee,scale=scale,
                    paths=item['paths'],states=item['states'],size=item['size'],vertices=item['nodes'],arcs=item['arcs'],
                    resources=item['resources'],method=label[:2],filter=label[2:-1],rep=label[-1],
                    generation=item['gen'],**meta,**scalar(run)))
    runs=table('computing',rows)
    a=runs.pivot_table(index=['seed','rep'],columns=['method','filter'],values='objective')
    print('maximum spread', (a.max(axis=1)-a.min(axis=1)).max())
    print(runs.groupby(['n','method','filter']).total.median().unstack([1,2]).round(3).to_string())
    print(runs.groupby(['n','status']).size().to_dict())


def anchor():
    rows=[]
    detail=[]
    flows=[]
    for item,loss in zip(records('anchor'),records('outage'),strict=True):
        meta=item['meta']
        assert meta['id']==loss['id']
        robust=item['runs']['robust']
        nom=item['runs']['nominal']
        variants=item['detail']
        stress=robust['stress']
        test=robust['test']
        bd=variants['benders0']
        choices=loss['variants']
        outage=choices['outage']
        r=meta['resources']
        perfect=max(x['objective'] for k,x in variants.items() if k.startswith('informed'))
        rows.append(dict(**scalar(meta),tons=meta['quantity'][0],actual=meta['quantity'][1],eta=item['eta'],ceiling=item['ceiling'],
              fit=robust['objective'],preparation=stress['activation']+stress['reservation'],nominal=nom['objective'],
              nominal_gap=nom['stress_short'],nominal_delivery=nom['test']['delivery'],delivery=test['delivery'],
              short=test['short'],kg=test['kg'],observed_intensity=test['intensity'],plan_kg=stress['kg'],
              planned=stress['delivery'],intensity=stress['intensity'],full_info=perfect,static=variants['static']['objective'],
              early=choices['early']['score']['delivery'],late=choices['late']['score']['delivery'],
              tied=choices['early']['optimal_tie'] and choices['late']['optimal_tie'],
              outage=outage['objective'],outage_limit=outage['ceiling'],outage_short=loss['robust_short'],
              outage_n=sum(outage['z'][:r]) if outage['z'] else None,
              quarter=choices['uniform']['objective'],quarter_n=sum(choices['uniform']['z'][:r]),
              control=choices['no_loss']['objective'],control_n=sum(choices['no_loss']['z'][:r]),
              EF=robust['wall'],BD=bd['wall'],iterations=bd['iterations'],opt=bd['opt'],feas=bd['feas'],
              gap=abs(robust['objective']-bd['objective'])))
        for label,run in {**item['runs'],**variants,**{'extra_'+k:v for k,v in choices.items()}}.items():
            detail.append(dict(id=meta['id'],case=label,**scalar(run)))
        for row in item['flows']:
            q=np.sum(row['d'])
            flows.append(dict(id=meta['id'],lane=meta['lane'],state=row['state'],tons=q,delta=q-meta['quantity'][0],
                     cost=row['cost'],nominal=row['same_supply_nominal'],volume=sum(row['x']),target_price=row['target_shadow']))
    a=table('anchors',rows)
    table('flows',flows)
    table('variants',detail)
    print(a[['lane','nominal_gap','fit','nominal','static','full_info','outage','outage_limit','outage_n','quarter','control','quarter_n','control_n','tied']].round(5).to_string(index=False))


def panel():
    runs=[]
    fairness=[]
    sequential=[]
    base=[]
    for group in ['anchor','annual']:
        for item in records(group):
            meta=item['meta']
            code=meta['id']
            base.append(dict(**scalar(meta),group=group,train=meta['quantity'][0],test=meta['quantity'][1],
                ceiling=item.get('ceiling'),eta=item.get('eta'),solver=item['runs'].get('robust',{}).get('status')))
            for key,ans in item['runs'].items():
                measured=scalar(ans.get('test',{}))
                measured.pop('residual',None)
                runs.append(dict(id=code,group=group,method=key,m=meta['m'],**scalar(ans),**measured))
                if key=='robust' and 'fair' in ans:
                    for i,d,x,low,high,balanced in ans['fair']['items']:
                        fairness.append(dict(id=code,group=group,lane=meta['lane'],i=i,rank=(i+.5)/meta['n'],demand=d,
                            ratio=x,low=low,high=high,fair=balanced,minimum=ans['fair']['minimum']))
                    seq,rev=ans['sequence']
                    sequential.append(dict(id=code,group=group,short=seq['short'],back=rev['short'],
                      cost=seq['cost'],reverse=rev['cost'],joint=(ans['stress']['kg']-ans['stress']['fixed'])/meta['ref']))
    table('cohorts',base)
    table('items',fairness)
    table('order',sequential)
    allruns=table('policies',runs)
    tab=allruns[allruns.group=='annual'].copy()
    common=tab.groupby('id').apply(lambda x:x.status.eq('optimal').all(),include_groups=False)
    print('common',sum(common))
    results=[]
    months=[]
    for method,frame in tab.groupby('method'):
        data=frame[frame.id.isin(common[common].index)]
        sums=data.groupby('m')[['delivery','kg','demand','short']].sum()
        sums['intensity']=sums.kg/sums.delivery.where(sums.delivery>1e-8)
        for m,row in sums.iterrows():
            months.append(dict(method=method,month=m,**row.to_dict()))
        results.append(dict(method=method,solved=frame.status.eq('optimal').sum(),paired=len(data),positive=(data.delivery>1e-8).sum(),
            met=(data.short<=1e-7).sum(),demand=data.demand.sum(),delivery=data.delivery.sum(),kg=data.kg.sum(),
            short=data.short.sum(),pooled=data.kg.sum()/data.delivery.sum(),months=sums.intensity.count(),
            monthly=sums.intensity.mean(),mean_q=data.filter(regex='_q$').sum(axis=1).mean(),
            **data.filter(regex='_(kg|open|tons)$').sum(axis=0).to_dict()))
    table('months',months)
    res=table('bench',results)
    print(res.iloc[:,:13].round(4).to_string(index=False))


if __name__=='__main__':
    TABLES.mkdir(exist_ok=True)
    anchor()
    panel()
    synthetic()
