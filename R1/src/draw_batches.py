"""Draw disjoint 2025 disruption batches before computing any booking outcomes."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from prepare import schedule, KEY, DATA, save


KEYS = ['day','origin','dest']


def exclude_neighbours(dates, origin, day):
    dates.setdefault(origin, set()).update(range(day - 3, day + 4))


def flight_records(frame):
    return frame.drop(columns=['day']).replace({np.nan: None}).to_dict('records')


def draw(raw, pilot):
    blocked = {}
    for file in sorted((DATA/'panel').glob('*.json')):
        for g in json.loads(file.read_text()):
            exclude_neighbours(blocked, g['origin'], pd.Timestamp(g['date']).toordinal())
    rates = pd.read_csv(DATA/'panel/rates.csv.gz')
    folder = DATA/'validation'
    cohort = []
    next_month = schedule(raw, 2025, 1)
    for month in range(1, 2 if pilot else 13):
        current = next_month
        next_month = schedule(raw, 2025 + int(month==12), month % 12 + 1)
        pool = pd.concat([current, next_month.loc[next_month.day.dt.day <= 3]], ignore_index=True)
        pool = pool.drop_duplicates(['day','carrier','flight','origin','dest','hhmm'])
        cancelled = pool.loc[(pool.day.dt.month==month) & (pool.cancelled==1)]
        prior = rates.loc[(rates.year==2024) & (rates.month==month), KEY+['tons']]
        data = cancelled.merge(prior, on=KEY, how='left',validate='many_to_one')
        days = data.groupby(KEYS,as_index=False).agg(n=('flight','size'), known=('tons','count'), weight=('tons','sum'))
        multiple = days.loc[days.n>=2]
        eligible = multiple.loc[(multiple.known==multiple.n) & (multiple.weight>0)]
        flights = pool.groupby(['origin','market'])
        batches = cancelled.groupby(KEYS)
        chosen = []
        checked = 0
        order = np.random.default_rng(2165+month).permutation(len(eligible))
        for row in eligible.iloc[order].itertuples():
            checked += 1
            day = row.day.toordinal()
            if day in blocked.get(row.origin, set()):
                continue
            exclude_neighbours(blocked, row.origin, day)
            items = batches.get_group((row.day, row.origin, row.dest)).sort_values(['release','carrier','flight'])
            at = int(items.release.max())
            network = flights.get_group((row.origin,items.market.iloc[0]))
            window = network.loc[network.release.between(at+30,at+2880) & network.elapsed.notna()]
            chosen.append(dict(id=f'v{month:02d}-{len(chosen)+1:03d}',month=month,date=str(row.day.date()),
                               origin=row.origin,dest=row.dest,at=at,items=flight_records(items),
                               flights=flight_records(window.sort_values(['release','carrier','flight']))))
            if len(chosen)==100:
                break
        counts = dict(month=month,multiple=len(multiple),eligible=len(eligible),examined=checked,
                      chosen=len(chosen),cancellations=sum(len(g['items']) for g in chosen))
        print(counts,flush=True)
        cohort.append(counts)
        if pilot:
            assert all(g['items'] and g['flights'] is not None for g in chosen)
            save(folder/'pilot.json',chosen[:4])
        else:
            if month==1:
                assert chosen[:4]==json.loads((folder/'pilot.json').read_text())
            save(folder/f'{month:02d}.json',chosen)
    if not pilot:
        pd.DataFrame(cohort).to_csv(folder/'selection.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    draw(args.raw,args.pilot)
