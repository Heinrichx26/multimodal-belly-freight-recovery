"""Recover the active movements, slack and marginal prices from each reference solution."""
from run import DATA, OUT, build, dispatch, tasks
from dataclasses import replace
import sys
import json
import numpy as np
import pandas as pd


def details(batch):
    key=batch['id']
    annual=json.loads((OUT/'anchor'/(key+'.json')).read_text())
    outage=json.loads((OUT/'outage'/(key+'.json')).read_text())['variants']
    net, _, meta=build(batch,DATA/'panel')
    supply=len(net.K)
    common=np.tile(net.K,(len(net.d),1))
    for label,amount in [('base',net.b),('no_loss',common*.25),('uniform',net.b*.25)]:
        variant=replace(net,b=amount)
        plan=annual['runs']['robust'] if label=='base' else outage[label]
        z=np.array(plan['z'])
        opening=z[:supply]
        reservation=z[supply:]
        for state, loads in enumerate(net.d):
            sol=dispatch(variant,state,z)
            assert sol['status']=='optimal'
            stored=annual['flows'][state]['x'] if label=='base' else plan['flows'][state]
            integrated=net.A@stored
            used=net.A@sol['x']
            space=opening*amount[state]
            assert np.max(np.maximum(used,integrated)-np.minimum(reservation,space))<1e-7
            assert np.max(net.D@stored-loads)<1e-7 and min(stored)>-1e-7
            assert sum(stored)>=.8*sum(loads)-1e-7
            # The extensive epigraph minimizes the maximum. Other state flows may have slack.
            excess=net.c@stored-sol['objective']
            assert excess>=-1e-7 and net.cost(z)+net.c@stored<=plan['objective']+1e-7
            if label=='base':
                assert abs(excess)<1e-7
            assert net.cost(z)+sol['objective']<=plan['objective']+1e-7
            dual=sol['dual'][len(loads):-1]
            for i in np.flatnonzero(opening>.5):
                movement=meta['options'][i]
                yield dict(id=key,case=label,state=state,service=i,mode=movement['mode'],
                           movement=' '.join(map(str,movement['key'])),dispatch=used[i],units=opening[i],
                           integrated=integrated[i],excess=excess,space=space[i],reservation=reservation[i],space_slack=space[i]-used[i],
                           booking_slack=reservation[i]-used[i],marginal_saving=-dual[i],
                           target=.8*sum(loads),target_price=-sol['dual'][-1],transport=sol['objective'])


if __name__=='__main__':
    pilot='--pilot' in sys.argv
    groups=[g for _,key,g in tasks('anchor') if not pilot or key=='09-00']
    frame=pd.DataFrame(row for group in groups for row in details(group))
    frame.to_csv(OUT/'tables'/('slack_pilot.csv' if pilot else 'slack.csv'),index=False)
    print(frame.groupby('case')[['space_slack','booking_slack','marginal_saving']].min())
    print('state plans',len(frame.drop_duplicates(['id','case','state'])))
