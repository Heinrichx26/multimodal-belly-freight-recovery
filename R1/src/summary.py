"""Reconcile paired scores, solve statuses, replication checks and the archived timing rerun."""
from report import records, table, TABLES, OUT
import json
import pandas as pd
import numpy as np


def read(name):
    return pd.read_csv(TABLES/(name+'.csv'))


def policies():
    extras=[]
    states=[]
    checks=json.loads((TABLES/'checks.json').read_text())
    ties=json.loads((TABLES/'prefix.json').read_text())
    for row in checks:
        for s,flow,cut,eta,threshold in row.get('checks',[]):
            states.append(dict(id=row['id'],state=s,flow=flow,cut=cut,eta=eta,threshold=threshold))
        for name,run in row.get('alternatives',{}).items():
            extras.append((row['id'],name,run))
    for row in ties:
        for name in ['early','late']:
            if name in row:
                run=row[name]
                assert abs(run['delta'])<1e-7
                extras.append((row['id'],name,run))
    cert=table('state_certificates',states)
    np.testing.assert_allclose(cert.flow,cert.cut,atol=1e-7)
    np.testing.assert_allclose(cert.eta,cert.threshold,atol=1e-6,equal_nan=True)
    assert len(cert)==1639
    results=[]
    for key,name,run in extras:
        info=dict(id=key,m=int(key[:2]),method=name,status=run['status'],delta=run.get('delta'))
        for field in ['short','delivery','kg','demand','fixed','residual']:
            info[field]=run.get('test',{}).get(field)
        results.append(info)
    extra=table('additional',results)
    main=read('policies').query('group=="annual"')
    full=pd.concat([main,extra],ignore_index=True)
    common=main.groupby('id').status.apply(lambda s:len(s)==16 and s.eq('optimal').all())
    matched=full[full.id.isin(common[common].index)]
    assert common.sum()==64 and matched.groupby('id').size().eq(22).all()
    assert matched.status.eq('optimal').all() and matched.residual.max()<1e-6
    figures=[]
    for name,group in matched.groupby('method'):
        feasible=full.query('method==@name').status.eq('optimal').sum()
        totals=group.groupby('m')[['delivery','kg']].sum()
        ratios=totals.kg/totals.delivery.where(totals.delivery>1e-8)
        figures.append(dict(method=name,feasible=feasible,met=(group.short<=1e-7).sum(),
            delivery=group.delivery.sum(),short=group.short.sum(),kg=group.kg.sum(),
            pooled=group.kg.sum()/group.delivery.sum(),months=ratios.count(),monthly=ratios.mean()))
    scores=table('all_rules',figures).set_index('method')
    print(scores.loc[['nominal','robust','nominal_time','robust_time','modules5','modules20','early','late']].round(5))
    short=matched.pivot(index='id',columns='method',values='short')
    delta=short.nominal-short.robust
    comparison=pd.DataFrame(dict(improvement=delta,better=delta>1e-7,worse=delta< -1e-7,tied=delta.abs()<=1e-7))
    comparison.groupby(comparison.index.str[:2]).sum().to_csv(TABLES/'monthly_change.csv',index_label='month')
    print(comparison.sum().to_dict())
    return main,extra


def ledger():
    entries=[]
    for i,group in enumerate(records('bridge'),1):
        for name,run in group.items():
            for phase in ['planned','test']:
                if phase not in run:
                    continue
                detail=run[phase]
                modes={k:v for k,v in detail.items() if k.endswith('_kg')}
                assert abs(sum(modes.values())-detail['kg'])<1e-5
                entries.append(dict(month=i,spec=name,phase=phase,kg=detail['kg'],
                    delivery=detail['delivery'],intensity=detail['intensity'],**modes))
    table('reconciliation',entries)


def register(main,extra):
    counts=[]
    def status(label,series):
        for flag,n in series.value_counts(dropna=False).items():
            counts.append(dict(family=label,status=flag,count=n))
    status('mathematical checks',pd.Series([v['status'] for v in json.loads((OUT/'smoke/math.json').read_text())]))
    for family,frame in read('computing').groupby('group'):
        status(family,frame.status)
    earlier=[]
    for item in records('timer_before'):
        for label,run in item['runs'].items():
            earlier.append(dict(seed=item['job'][3],method=label[:2],filter=label[2:-1],rep=int(label[-1]),
                                original=run['status'],original_time=run['total']))
    if earlier:
        keys=['seed','method','filter','rep']
        final=read('computing').query('n==48')[keys+['status','total']]
        pairs=pd.DataFrame(earlier).merge(final,on=keys,validate='1:1')
        assert len(pairs)==126
        pairs.to_csv(TABLES/'timing_rerun.csv',index=False)
        status('superseded timing',pairs.original)
    status('reference',read('variants').status)
    status('reference bridge',pd.Series([r['status'] for row in records('bridge') for r in row.values()]))
    status('additional eligibility',read('cohorts').query('group=="annual"').status)
    status('additional original 16',main.status)
    is_tie=extra.method.isin(['early','late'])
    status('time and modules',extra.loc[~is_tie].status)
    status('robust ties',extra.loc[is_tie].status)
    status('nominal ties',read('matched').query('rule=="nominal"').status)
    if (TABLES/'frontier.csv').exists():
        charges=read('frontier')
        status('separate objectives and budgets',charges.loc[charges.case!='price1'].status)
        for field,baseline in [('access','minimum_charge'),('kg','price0')]:
            grid=charges.pivot(index='id',columns='case',values=field)
            for column in ['minimum_budget','price1','price5']:
                gap=(grid[column]-grid[baseline]).dropna()
                print(field,column,'matched groups',len(gap),'max absolute difference',gap.abs().max())
    status('aviation pilot',pd.Series([r['status'] for row in records('pilot') for r in row['runs'].values()]))
    print(table('status',counts).to_string(index=False))


if __name__=='__main__':
    main,extra=policies()
    ledger()
    register(main,extra)
