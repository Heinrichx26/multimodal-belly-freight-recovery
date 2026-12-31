"""Trade-offs between simulated booking charges and worst physical emissions."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import sys

from run import tasks
from aviation import build
from model import DATA, OUT, save, extensive
import numpy as np
import pandas as pd
import psutil

FOLDER=OUT/'frontier'
EPS=1e-8


def solve(group):
    key=group['id']
    file=FOLDER/(key+'.json')
    if file.exists():
        return key,'reused'
    base=json.loads((OUT/'annual'/file.name).read_text())['runs']['robust']
    net,_,meta=build(group,DATA/'panel')
    fixed=np.array([v['committed'] for v in meta['options']])/meta['ref']
    prices=(net.f-fixed,net.h)
    physical=replace(net,f=fixed,h=net.h*0)
    charges=replace(net,f=prices[0],c=net.c*0)
    high=replace(net,f=fixed+5*prices[0],h=5*net.h)
    result={}

    def trial(label,problem,**options):
        answer=extensive(problem,**options)
        flow=answer.pop('flow')
        result[label]=answer
        if answer['status']=='optimal':
            z=answer['z']
            access=charges.cost(z)
            component=answer['objective']-access*(5 if label=='price5' else 0)
            answer.update(access=access)
            if label!='minimum_charge':
                worst=physical.cost(z)+max(flow@physical.c)
                assert abs(component-worst)<1e-6
                answer.update(physical=worst,kg=worst*meta['ref'])
        return answer

    zero=trial('price0',physical)
    five=trial('price5',high)
    minimum=trial('minimum_charge',charges)
    if base['status']=='optimal':
        z=np.array(base['z'])
        access=charges.cost(z)
        emission=base['objective']-access
        result['price1']=dict(status='optimal',access=access,physical=emission,kg=emission*meta['ref'])
        if minimum['status']=='optimal':
            limited=trial('minimum_budget',physical,budget=minimum['objective']+EPS,budget_prices=prices)
            if all(v['status']=='optimal' for v in result.values()):
                cost=[limited['access'],five['access'],access,zero['access']]
                impact=[zero['physical'],emission,five['physical'],limited['physical']]
                assert min(np.diff(cost))>=-1e-6,(key,cost)
                assert min(np.diff(impact))>=-1e-6,(key,impact)
                assert limited['access']<=minimum['objective']+1e-6
    else:
        assert base['status']=='infeasible'
        assert all(v['status']=='infeasible' for v in result.values())
    save(file,result)
    return key, [item['status'] for item in result.values()]


def summary(keys,pilot):
    rows=[]
    for key in keys:
        data=json.loads((FOLDER/(key+'.json')).read_text())
        for name,record in data.items():
            rows.append(dict(id=key,case=name,**{k:record.get(k) for k in ('status','access','physical','kg','residual','objective','bound')}))
    frame=pd.DataFrame(rows)
    file='frontier_pilot.csv' if pilot else 'frontier.csv'
    folder=OUT/'tables'
    folder.mkdir(parents=True,exist_ok=True)
    frame.to_csv(folder/file,index=False)
    print(frame.groupby(['case','status']).size())
    print(frame.groupby('case')[['access','physical','kg','residual']].mean())
    if not pilot:
        assert len(keys)==74


if __name__=='__main__':
    pilot='--pilot' in sys.argv
    groups=[]
    for _,key,group in tasks('annual'):
        if pilot and key not in {'01-01','01-02'}:
            continue
        record=json.loads((OUT/'annual'/(key+'.json')).read_text())
        if 'robust' in record.get('runs',{}):
            groups.append(group)
    workers=max(1,min(6,psutil.cpu_count(logical=False)-2,int(psutil.virtual_memory().available/3e9)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(solve,groups):
            print(item,flush=True)
    summary([g['id'] for g in groups],pilot)
