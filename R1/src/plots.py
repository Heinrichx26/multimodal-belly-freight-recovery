"""Publication figures from saved decisions and operating records."""
import json
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
folder=parser.parse_args().output
folder.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,
                     'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.65,'axes.labelpad':3,'axes.titleweight':'bold','axes.titlesize':10,
                     'legend.frameon':False,'xtick.direction':'out','ytick.direction':'out'})
blue,teal,red,grey='#173e5c','#117461','#aa4d31','#68737a'


def canvas():
    fig,ax=plt.subplots(1,2,figsize=(6.7,2.55),layout='constrained')
    for a in ax:
        a.grid(axis='y',color='#dfe3e6',linewidth=.5)
        a.set_axisbelow(True)
    return fig,ax


def export(fig,name):
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight',pad_inches=.025)
    fig.savefig(folder/(name+'.svg'),bbox_inches='tight',pad_inches=.025)
    plt.close(fig)


def case(m):
    return json.loads((OUT/'anchor'/f'{m:02d}-00.json').read_text())


summary=pd.read_csv(OUT/'tables/anchors.csv')
fig,(a,b)=canvas()
for m,color,style in [(1,blue,'-'),(6,teal,'--'),(9,red,':')]:
    record=case(m)
    opt=record['meta']['options']
    incidence=np.array([v['time'] for v in opt])<=np.array(record['meta']['deadline'])[:,None]
    d=np.array([v['d'] for v in record['flows']])
    cap=np.array([v['b'] for v in record['flows']])@incidence.T
    x=np.linspace(0,.12,501)
    y=[min(1.,np.min(1+(k*cap-np.cumsum(d,axis=1))/d.sum(1)[:,None])) for k in x]
    a.plot(x,y,color=color,linestyle=style,lw=1.8,label=['','January','','','','','June','','','September'][m])
    a.scatter(record['eta'],.8,s=16,color=color,zorder=4)
a.axhline(.8,color=grey,lw=.8,linestyle='-.')
a.set(xlabel='Remaining capacity multiplier',ylabel='Feasible share',ylim=(-.02,1.04),xlim=(0,.12),xticks=[0,.04,.08,.12])
a.set_title('(a) Common capacity loss')
a.legend(loc='lower right',fontsize=8.5)
t=np.array(case(1)['detail']['benders0']['trace'],float)
b.step(t[:,0],t[:,1],where='post',color=blue,lw=1.7,label='Lower bound')
b.plot(t[:,0],t[:,2],'s--',color=red,ms=4,label='Upper bound')
b.set(xlabel='Master iteration',ylabel='Cost index',ylim=(-.03,1.04),xticks=[1,5,10,15,20,22])
b.set_title('(b) January convergence')
b.annotate('0.892',xy=(22,.892),xytext=(11,.69),arrowprops={'arrowstyle':'->','lw':.7})
b.legend(loc='center left',fontsize=8.5)
export(fig,'envelope')

fig,(a,b)=canvas()
x=np.arange(1,13)
a.bar(x,summary.planned,color='#b4c7d4',edgecolor=blue,width=.76,lw=.55,label='Planned stress delivery')
a.scatter(x,summary.delivery,marker='o',s=21,color=red,label='Evaluation delivery')
a.set(ylabel='Short tons',xlabel='Month in 2025',xticks=x,ylim=(-.09,2.55))
a.set_title('(a) Delivery by batch')
a.legend(loc='upper left',fontsize=8.5)
b.plot(x,summary.intensity,'o-',color=blue,ms=4,lw=1.1,label='Planned')
b.scatter(x,summary.observed_intensity,marker='x',s=30,color=red,zorder=4,label='Evaluation')
b.set(ylabel='Kilograms per short ton',xlabel='Month in 2025',xticks=x,ylim=(0,435))
b.set_title('(b) Emission intensity')
b.legend(loc='upper left',fontsize=8.5)
b.annotate('385.1',xy=(12,385),xytext=(8,379),arrowprops={'arrowstyle':'->','lw':.7})
export(fig,'delivery')

fig,(a,b)=canvas()
items=pd.read_csv(OUT/'tables/items.csv').query('group=="annual"')
for label,color,marker,key in [('Initial allocation',blue,'o','ratio'),('Maximin tie rule',red,'s','fair')]:
    y=items.groupby(pd.cut(items['rank'],[0,1/3,2/3,1]),observed=True)[key].mean()
    a.plot([1,2,3],y,color=color,marker=marker,lw=1.4,label=label)
a.set(ylabel='Mean individual share',xticks=[1,2,3],xticklabels=['First','Middle','Last'],ylim=(0,1.08),xlabel='Release group')
a.set_title('(a) Who absorbs the shortfall?')
a.legend(loc='lower right',fontsize=8.5)
policies=pd.read_csv(OUT/'tables/bench.csv')
names=['Nominal','Robust','Zheng','Lee','Zhang','Filom','Zhou','Ding','Zhu']
labels=[(-3,6),(-3,6),(-25,-10),(-1,6),(-14,-13),(-15,6),(4,-5),(4,-3),(-7,6)]
for j,label in enumerate(names):
    row=policies[policies.method==label.lower()].iloc[0]
    b.scatter(row.delivery,row.met,marker='D' if j<2 else 'o',s=22,color=red if j==1 else blue)
    b.annotate(label,(row.delivery,row.met),xytext=labels[j],textcoords='offset points',fontsize=8)
b.set(xlabel='Total delivery in short tons',ylabel='Targets met out of 64',xlim=(7,18.5),ylim=(18,53))
b.set_title('(b) Evaluation across policies')
export(fig,'tradeoff')
