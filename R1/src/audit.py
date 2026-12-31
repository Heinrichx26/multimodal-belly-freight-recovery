"""Validation, dependencies and arithmetic bridges. No optimization calls."""
import argparse
import pandas as pd
from aviation import *
from prepare import summaries


def validate(folder,pilot):
    tab=pd.read_csv(DATA/'panel'/'rates.csv.gz')
    if pilot:
        tab=tab[tab.month<=2]
    keys=['carrier','origin','dest','month']
    data=tab.query('year==2025').merge(tab.query('year==2024'),on=keys,suffixes=('','_lag'))
    adj=tab.copy()
    adj['year']+=(adj.month==12).astype(int)
    adj['month']=adj.month%12+1
    adjacent=tab.query('year==2025').merge(adj.query('year==2025'),on=keys,suffixes=('','_lag'),validate='one_to_one')
    rows=[]
    for key,frame in [('yoy',data),('lag',adjacent)]:
        for m,group in frame.groupby('month'):
            stats=dict(month=m,lag=key,matched=len(group))
            for col in ['tons','cap','payload','passengers']:
                base=group[col]
                pred=group[col+'_lag']
                if col in ['payload','passengers']:
                    base=base/group.legs
                    pred=pred/group.legs_lag
                stats[col]=((base-pred).abs()*group.legs).sum()/(base*group.legs).sum()
            rows.append(stats)
    scores=pd.DataFrame(rows)
    scores.to_csv(folder/'accuracy.csv',index=False)
    print(scores.groupby('lag').median().round(5))
    # Dependency measured on the same matched segment. Remove shared freight subtraction mechanically.
    data['rise']=data.tons-data.tons_lag
    data['loss']=data.cap_lag-data.cap
    data['independent_loss']=data.cap_lag-np.maximum(0,(data.payload-220*data.passengers)/2000/data.legs-data.tons_lag)*.5
    data['payload_change']=data.payload/data.legs-data.payload_lag/data.legs_lag
    data['passenger_change']=data.passengers/data.legs-data.passengers_lag/data.legs_lag
    data['high']=data.rise>data.rise.quantile(.90)
    data['low']=data.loss>data.loss.quantile(.90)
    reports=[]
    for m,a in data.groupby('month'):
        reports.append(dict(month=m,n=len(a),corr=a.rise.corr(a.loss,method='spearman'),
                        adjusted=a.rise.corr(a.independent_loss,method='spearman'),
                        tail=(a.high&a.low).mean(),product=a.high.mean()*a.low.mean()))
    blocks=pd.DataFrame(reports)
    blocks.to_csv(folder/'residual.csv',index=False)
    rng=np.random.default_rng(2165)
    for col in ['corr','adjusted','tail','product']:
        print(col,blocks[col].mean(),np.quantile(rng.choice(blocks[col],size=(10000,len(blocks))).mean(1),[.025,.975]))
    obs=pd.read_csv(DATA/'sfo.csv')
    obs=obs[obs.activity_type_code=='Enplaned'].groupby('activity_period').sum_cargo_weight_lbs.sum()
    reported=tab.query('year==2025 and origin=="SFO"').groupby('month')[['freight','mail']].sum().sum(axis=1)
    obs.index=obs.index%100
    a=pd.DataFrame({'BTS':reported,'airport':obs}).dropna()
    print('SFO',a.sum().to_dict(),(a.BTS-a.airport).abs().sum()/a.airport.sum())
    a.to_csv(folder/'sfo_check.csv')
    t=pd.read_csv(DATA/'panel'/'types.csv.gz').query('year==2025').copy()
    t['cap_type']=np.maximum(0,t.payload-220*t.passengers-t.freight-t.mail)/4000
    t['residual']=t.cap_type/t.legs
    t['freight_rate']=(t.freight+t.mail)/2000/t.legs
    grouped=t.groupby(keys).agg(types=('aircraft_type','size'),sum_type=('cap_type','sum'),minimum=('residual','min'),maximum=('residual','max')).reset_index()
    temp=grouped.merge(tab.query('year==2025'),on=keys)
    mixed=temp.query('types>1')
    print('types',len(mixed),len(temp),(mixed.maximum-mixed.minimum).median(),temp.sum_type.sum()/(temp.cap*temp.legs).sum())
    t.groupby('aircraft_type').agg(legs=('legs','sum'),capacity=('cap_type','sum'),passengers=('passengers','sum'),
       payload=('payload','sum'),freight=('freight','sum'),mail=('mail','sum')).to_csv(folder/'types.csv')
    save(folder/'diagnostics.json',dict(records=len(data),mixed=len(mixed),groups=len(temp),spread=(mixed.maximum-mixed.minimum).median(),
        lift=temp.sum_type.sum()/(temp.cap*temp.legs).sum(),matched=data.legs.sum()/tab.query('year==2025').legs.sum(),
        mean=blocks.mean().to_dict()))


def legacy(folder):
    source=DATA/'previous'
    old=pd.read_csv(source/'anchor.csv')
    old['old_ratio']=old.extensive_objective/(.8*old.demand_short_tons)
    old['worst_delivered']=.8*old.demand_short_tons*(1+.15/old.demands)
    old['corrected']=old.extensive_objective/old.worst_delivered
    old.to_csv(folder/'old_panel.csv',index=False)
    print('old',old.old_ratio.min(),old.old_ratio.max(),old.old_ratio.mean(),old.corrected.mean())
    versions=[]
    for file in source.glob('*detail.csv'):
        data=pd.read_csv(file)
        if 'success' not in data:
            continue
        versions.append(dict(name=file.name,records=len(data),success=(data.success==True).sum(),failed=(data.success==False).sum()))
        if file.name=='full_candidate_timeaware_2025_12m_10e_4s_detail.csv':
            a=data.query('method=="integrated_passenger_freight_stochastic"').set_index(['month','stage'])
            b=data.query('method=="joint_air_cargo_fleet_flow"').set_index(['month','stage'])
            delta=(a.select_dtypes('number')-b.select_dtypes('number')).abs()
            delta.to_csv(folder/'old_equality.csv')
            print('delta',delta.max().to_dict())
            for name,t in data.query('stage=="test"').groupby('method'):
                if name=='time_expanded_integer_carbon':
                    print('old time aware',t.expected_emissions_kgco2e.sum()/t.expected_recovered_short_tons.sum(),t.kgco2e_per_recovered_short_ton.mean())
    counts=pd.DataFrame(versions)
    counts.to_csv(folder/'old_attempts.csv',index=False)
    print(counts.sum(numeric_only=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    pilot=parser.parse_args().pilot
    folder=OUT/('audit_pilot' if pilot else 'audit')
    folder.mkdir(exist_ok=True)
    validate(folder,pilot)
    legacy(folder)
