"""Run cohorts independently. Reuse complete outputs and preserve each failed attempt."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from concurrent.futures import ProcessPoolExecutor
from time import time
import psutil
import platform
import argparse
import traceback
from policies import *
from omega_recovery.synthetic import SyntheticDesign,generate_synthetic_instance


def synthetic(job,quick):
    family,n,horizon,seed,scale,fee,limit=job
    start=perf_counter()
    instance=generate_synthetic_instance(SyntheticDesign(family,n,horizon,seed),apply_dominance=False)
    net=matrices(instance,scale=scale,price=fee,sample=limit,seed=seed)
    build=perf_counter()-start
    results=dict(nodes=len(instance.nodes),arcs=len(instance.arcs),resources=len(net.K),paths=len(net.c),
                 size=(1+2*n)*(1+len(net.K)),states=len(net.d),gen=build,job=job,runs={})
    baseline=None
    for rep in range(2):
        for variant in ['raw','pair','mix','strong']:
            tick=perf_counter()
            data,proof=(net,{}) if variant=='raw' else reduce_paths(net,variant in ['mix','strong'])
            prep=perf_counter()-tick
            tag=variant+str(rep)
            results[tag]=dict(kept=len(data.c),removed=len(proof),seconds=prep)
            if variant=='mix' and rep==0:
                results['proof']=proof
            for method in ['EF','BD']:
                if variant=='strong' and method=='EF':
                    continue
                limit_left=max(0.,30-prep-build)
                if method=='EF':
                    ans=shrink(extensive(data,limit=limit_left))
                else:
                    ans=decompose(data,strengthen=variant=='strong',limit=limit_left)
                ans.update(total=ans['wall']+prep+build,peak_mb=psutil.Process().memory_info().peak_wset/2**20
                           if os.name=='nt' else psutil.Process().memory_info().rss/2**20)
                if ans['status']=='optimal':
                    if baseline is None:
                        baseline=ans['objective']
                    assert abs(ans['objective']-baseline)<1e-5
                results['runs'][method+tag]=ans
    return results


def run(task):
    group,key,job=task
    path=OUT/group/(key+'.json')
    if path.exists():
        return key+' reused'
    started=time()
    try:
        Solver([1.],[[1.]],[1.]).solve()
        if group in ['medium','scale']:
            result=synthetic(job,group=='medium')
        else:
            result=experiment(job,DATA/'panel',job['id'].endswith('-00'),group=='pilot')
        result['seconds']=time()-started
        save(path,result)
        return f"{key} {result.get('meta',{}).get('status','done')} {round(result['seconds'],2)}"
    except Exception as err:
        save(OUT/'errors'/f'{group}-{key}-{int(started)}.json',dict(group=group,id=key,
             error=str(err),seconds=time()-started,trace=traceback.format_exc().replace(str(ROOT),'project')))
        return f'{key} failed {str(err)[:120]}'


def tasks(group):
    if group in ['pilot','anchor','annual']:
        source='pilot' if group=='pilot' else 'panel'
        for file in sorted((DATA/source).glob('*.json')):
            for g in json.loads(file.read_text()):
                if group=='pilot' or (group=='anchor')==g['id'].endswith('-00'):
                    yield group,g['id'],g
    else:
        for j,family in enumerate(['hub-and-spoke','grid','transfer-rich']):
            for n,horizon,limit in ([(8,7,12)] if group=='medium' else [(4,6,None),(12,7,32),(24,8,48),(48,9,64)]):
                for i in range(2 if group=='medium' else 3):
                    scale=[.95,1.35,1.8][i]*n/6
                    price=[1.,2.,.5][i]
                    seed=2165+1000*j+n*10+i
                    yield group,f'{j}-{n:02d}-{i}',(family,n,horizon,seed,scale,price,limit)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=['pilot','anchor','annual','medium','scale'])
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--size',type=int)
    opts=parser.parse_args()
    jobs=[job for job in tasks(opts.group) if not opts.size or job[2][1]==opts.size]
    cores=min(len(jobs),opts.workers,max(1,psutil.cpu_count(logical=False)-2),max(1,int(psutil.virtual_memory().available/3e9)))
    start=time()
    with ProcessPoolExecutor(max_workers=cores) as pool:
        for outcome in pool.map(run,jobs):
            print(outcome,flush=True)
    save(OUT/'logs'/f'{opts.group}-{opts.size or 0}-{int(start)}.json',dict(threads=1,workers=cores,
        jobs=[job[1] for job in jobs],wall=time()-start,processor=platform.processor(),
        python=platform.python_version(),highs=hs.Highs().version(),machine=platform.machine()))
