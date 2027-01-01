"""Rebuild paired booking and cancellation tables from stored solutions alone."""
from collections import Counter
import json
import sys
import numpy as np
import pandas as pd
from model import OUT


TOL = 1e-7
PILOT_IDS = {'01-01','01-02','01-07','04-03','06-09','v01-001','v01-002','v01-003','v01-004'}


def paired(months, difference, repeats):
    by_month = pd.DataFrame(dict(month=months,delta=difference)).groupby('month').delta.agg(['sum','size'])
    size = len(by_month)
    draws = np.random.default_rng(2165).integers(0,size,(repeats,size))
    totals = by_month['sum'].to_numpy()
    counts = by_month['size'].to_numpy()
    fractions = 100*totals[draws].sum(1)/counts[draws].sum(1)
    low, high = np.quantile(fractions,[.025,.975])
    omitted = 100*(totals.sum()-totals)/(counts.sum()-counts) if size>1 else [np.nan]
    return dict(gained=(difference>0).sum(),lost=(difference<0).sum(),change=100*difference.mean(),
                low=low,high=high,minimum=min(omitted),maximum=max(omitted))


def ledger(pilot):
    checks = json.loads((OUT/'tables/protection.json').read_text())
    rows = []
    attempts = Counter()
    for file in sorted((OUT/'reserve').glob('*.json')):
        record = json.loads(file.read_text())
        key = record['id']
        if pilot and key not in PILOT_IDS:
            continue
        if file.name.startswith('error-'):
            attempts['interrupted'] += 1
            continue
        source = 'draw' if key.startswith('v') else 'ranked'
        attempts.update(record['runs'].values())
        base = dict(sample=source,id=key,month=record['month'],n=record['n'],status=record['status'],
                    ceiling=record.get('ceiling'),demand=record['estimates'][1])
        if record['status']!='paired':
            extension = record.get('extension',{})
            rows.append(dict(base,preference='none',rule='longer',ceiling48=record.get('ceiling48'),
                             **{k:v for k,v in extension.items() if k not in ('z','demand')}))
            continue
        path = OUT/'extension'/file.name
        longer = json.loads(path.read_text()) if path.exists() else {}
        for side, plans in record['decisions'].items():
            test = checks[key][side]
            plans['funded'] = test['funded']
            if side in longer:
                plan = longer[side]
                attempts.update([plan['status'],plan['selection']])
                plans['extended'] = plan
            ceiling = record['loss_ceiling']
            protected = ceiling >= .8-TOL
            fixed = test['fixed_trucks'] >= .8-TOL
            assert protected == ('top' in plans)
            assert fixed == (side not in longer)
            if protected:
                assert fixed == (plans['backup']['fixed'] <= plans['robust']['fixed'] + 1e-6)
                assert plans['top']['prep'] <= plans['backup']['prep'] + 1e-6
            group = 'existing_fleet' if fixed else ('truck' if protected else 'deadline')
            for rule, item in plans.items():
                if 'delivery' not in item:
                    assert item['status']=='infeasible'
                    continue
                data = {k:item[k] for k in ['delivery','short','kg','fixed','prep','charge',
                                            'quantity','openings','protected','worst','residual']}
                rows.append(dict(base,preference=side,rule=rule,group=group,
                                 share=test.get(rule+'_share'),loss_ceiling=ceiling,
                                 current_full=test['current_full'],extra=item['prep']-plans['robust']['prep'],
                                 **data))
    print('solver counts',attempts)
    return pd.DataFrame(rows)


def cohorts(frame):
    yield 'all',frame.loc[frame.rule.isin(['nominal','funded','robust'])]
    for name,mask,rules in [
        ('feasible',frame.group!='deadline',['robust','top','backup']),
        ('existing_fleet',frame.group=='existing_fleet',['robust','top','backup']),
        ('truck',frame.group=='truck',['robust','top','backup','extended']),
        ('deadline',frame.group=='deadline',['robust','extended']),
        ('longer',frame.group!='existing_fleet',['robust','extended'])]:
        yield name,frame.loc[mask & frame.rule.isin(rules)]


def compare(ledger, pilot):
    results = []
    for (sample,side),panel in ledger.query("status=='paired'").groupby(['sample','preference']):
        for group,subset in cohorts(panel):
            baseline = {'all':'nominal','feasible':'top','existing_fleet':'top','truck':'top'}.get(group,'robust')
            before = subset.loc[subset.rule==baseline].set_index('id')
            for name,raw in subset.groupby('rule'):
                data = raw.set_index('id').loc[before.index]
                assert len(data)==len(raw)==len(before)
                assert np.allclose(data.demand,before.demand)
                success = (data.short<TOL).astype(int)
                diff = success-(before.short<TOL).astype(int)
                stats = paired(data.month,diff,100 if pilot else 10000)
                results.append(dict(sample=sample,side=side,group=group,rule=name,n=len(data),
                                    met=success.sum(),delivery=data.delivery.sum(),deficit=data.short.sum(),
                                    volume=data.demand.sum(),emissions=data.kg.sum(),
                                    pooled=data.kg.sum()/data.delivery.sum() if data.delivery.sum()>0 else np.nan,
                                    extra=data.extra.median(),fixed=data.fixed.sum(),charge=data.charge.mean(),
                                    quantity=data.quantity.sum(),original=(data.share>=.8-TOL).sum() if data.share.notna().all() else np.nan,
                                    protected=(data.worst<TOL).sum(),reference=baseline,**stats))
    return pd.DataFrame(results)


if __name__=='__main__':
    pilot = '--pilot' in sys.argv
    decisions = ledger(pilot)
    counts = decisions.drop_duplicates('id').groupby(['sample','status']).size()
    print(counts)
    summary = compare(decisions, pilot)
    print(summary.query("sample=='draw' and group in ['all','feasible','longer']")[
        ['side','group','rule','n','met','delivery','deficit','pooled','protected','change','low','high']].round(3).to_string(index=False))
    if not pilot:
        decisions.to_csv(OUT/'tables/reserve.csv',index=False)
        summary.to_csv(OUT/'tables/comparisons.csv',index=False)
