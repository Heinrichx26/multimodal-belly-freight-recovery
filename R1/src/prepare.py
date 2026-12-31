"""Construct auditable monthly cohorts from BTS distributions."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
from model import DATA,OUT,save

KEY=['carrier','origin','dest']
FLIGHT='FlightDate Reporting_Airline Flight_Number_Reporting_Airline Origin Dest OriginState DestState DestCityMarketID CRSDepTime CRSElapsedTime Cancelled Diverted DepDelay ArrDelay Distance'.split()
T100='UNIQUE_CARRIER ORIGIN DEST DEPARTURES_PERFORMED PAYLOAD SEATS PASSENGERS FREIGHT MAIL AIRCRAFT_CONFIG AIRCRAFT_TYPE'.split()


def read(path,fields):
    with ZipFile(path) as archive:
        with archive.open(max(archive.infolist(),key=lambda z:z.file_size)) as csv:
            return pd.read_csv(csv,usecols=fields,low_memory=False)


def traffic(raw,year,m):
    tab=read(raw/'bts_t100_domestic_segment'/f't100_domestic_segment_all_carriers_{year}_{m:02d}.zip',T100)
    tab=tab.loc[(tab.DEPARTURES_PERFORMED>0)&(tab.SEATS>0)&(tab.AIRCRAFT_CONFIG==1)].copy()
    tab.columns=tab.columns.str.lower()
    tab=tab.rename(columns={'unique_carrier':'carrier','departures_performed':'legs'})
    tab=tab.groupby(KEY+['aircraft_type'],as_index=False)['legs payload seats passengers freight mail'.split()].sum()
    tab['year']=year
    tab['month']=m
    return tab


def summaries(tab):
    df=tab.groupby(KEY+['year','month'],as_index=False)['legs payload seats passengers freight mail'.split()].sum()
    df['tons']=(df.freight+df.mail)/2000/df.legs
    df['cap']=np.maximum(0,df.payload-220*df.passengers-df.freight-df.mail)/4000/df.legs
    return df


def schedule(raw,year,m):
    df=read(raw/'bts_on_time'/f'bts_on_time_{year}_{m:02d}.zip',FLIGHT)
    df=df.rename(columns=dict(zip(FLIGHT,'day carrier flight origin dest os ds market hhmm elapsed cancelled diverted dep_delay arr_delay miles'.split())))
    df['day']=pd.to_datetime(df.day)
    df['release']=((df.day-pd.Timestamp('2025-01-01')).dt.days*1440+df.hhmm//100*60+df.hhmm%100).astype(int)
    return df


def cohort(raw,m,tt,smoke):
    old=pd.read_csv(DATA/'anchors.csv').query('month==@m').iloc[0]
    df=schedule(raw,2025,m)
    late=schedule(raw,2025+int(m==12),m%12+1)
    late=late.loc[late.day.dt.day<=3]
    count=len(df)
    df=df.drop_duplicates(['day','carrier','flight','origin','dest','hhmm'])
    cancelled=df.loc[df.cancelled==1].copy()
    pivot=cancelled.merge(tt.query('year==2024 and month==@m')[KEY+['tons']],on=KEY,how='left')
    summary=pivot.groupby(['day','origin','dest'],as_index=False).agg(n=('flight','size'),known=('tons','count'),positive=('tons',lambda x:(x>0).sum()),tons=('tons','sum'))
    ranked=summary.query('n>=2').sort_values(['n','day','origin','dest'],ascending=[False,True,True,True])
    pool=pd.concat([df,late],ignore_index=True).drop_duplicates(['day','carrier','flight','origin','dest','hhmm'])
    queue=[(pd.Timestamp(old.flight_date),old.origin,old.destination,old.disrupted_carrier)]
    for row in ranked.itertuples():
        if all(row.origin!=o or abs((row.day-d).days)>3 for d,o,_,_ in queue):
            queue.append((row.day,row.origin,row.dest,None))
        if len(queue)==(3 if smoke else 11):
            break
    groups=[]
    for j,(day,o,a,carrier) in enumerate(queue):
        items=cancelled.loc[(cancelled.day==day)&(cancelled.origin==o)&(cancelled.dest==a)]
        if carrier:
            items=items.loc[items.carrier==carrier]
            assert len(items)==old.cancelled_flights,(m,len(items))
        items=items.sort_values(['release','carrier','flight'])
        time=int(items.release.max())
        flights=pool.loc[(pool.origin==o)&(pool.market==items.market.iloc[0])&pool.release.between(time+30,time+2880)&pool.elapsed.notna()]
        records=lambda x: x.drop(columns=['day']).replace({np.nan:None}).to_dict('records')
        groups.append(dict(id=f'{m:02d}-{j:02d}',month=m,date=str(day.date()),origin=o,dest=a,
                           at=time,items=records(items),flights=records(flights.sort_values(['release','carrier','flight']))))
    return groups,dict(month=m,raw=count,unique=len(df),cancelled=len(pivot),known=pivot.tons.count(),
        positive=(pivot.tons>0).sum(),tons=pivot.tons.sum(),batches=len(summary),multiple=len(ranked),
        chosen=sum(len(g['items']) for g in groups),groups=len(groups))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('--smoke',action='store_true')
    opts=p.parse_args()
    folder=DATA/('pilot' if opts.smoke else 'panel')
    folder.mkdir(exist_ok=True)
    months=[1,10] if opts.smoke else range(1,13)
    tab=pd.concat([traffic(opts.raw,y,m) for y in (2024,2025) for m in months],ignore_index=True)
    tab.to_csv(folder/'types.csv.gz',index=False)
    tt=summaries(tab)
    tt.to_csv(folder/'rates.csv.gz',index=False)
    counts=[]
    for month in months:
        groups,counts_m=cohort(opts.raw,month,tt,opts.smoke)
        save(folder/f'{month:02d}.json',groups)
        counts.append(counts_m)
        print(counts_m,flush=True)
    pd.DataFrame(counts).to_csv(folder/'funnel.csv',index=False)
    airports=pd.read_csv(opts.raw/'reference'/'ourairports_airports.csv',usecols=['iata_code','latitude_deg','longitude_deg','iso_country','scheduled_service'])
    airports.query('iso_country=="US" and scheduled_service=="yes"').dropna().to_csv(folder/'coords.csv',index=False)
