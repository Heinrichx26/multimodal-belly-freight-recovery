"""Publication figures from saved decisions and operating records."""
import json
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import calendar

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
navy,green,clay,grey='#163f5c','#117565','#ac4927','#637584'
faint='#dce4e8'
months=calendar.month_abbr[1:]
index=np.arange(12)


def canvas(height=2.55,ratio=(1,1),grid='y'):
    fig,axes=plt.subplots(1,2,figsize=(6.8,height),layout='constrained',width_ratios=ratio)
    fig.get_layout_engine().set(wspace=.06)
    for ax in axes:
        ax.grid(axis=grid,color=faint,linewidth=.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5,labelsize=9)
        ax.spines[['left','bottom']].set_color(grey)
    return fig,axes


def export(fig,name):
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight',pad_inches=.03)
    fig.savefig(folder/(name+'.svg'),bbox_inches='tight',pad_inches=.03)
    plt.close(fig)


def case(m):
    return json.loads((OUT/'anchor'/f'{m:02d}-00.json').read_text())


def label(ax,point,words,shift,colour=navy,align='left'):
    ax.annotate(words,point,xytext=shift,textcoords='offset points',ha=align,va='center',
                fontsize=9,color=colour,bbox=dict(facecolor='white',edgecolor='none',pad=.2))


def key(ax,where='upper left',columns=1):
    ax.legend(loc=where,fontsize=8.8,ncol=columns,columnspacing=1.1,handletextpad=.4,
              borderaxespad=.2,handlelength=1.65,labelspacing=.32)


summary=pd.read_csv(OUT/'tables/anchors.csv')
fig,(a,b)=canvas(2.58)
for m,color,style,marker in [(1,navy,'-','o'),(6,clay,'--','s'),(9,green,':','^')]:
    record=case(m)
    options=record['meta']['options']
    incidence=np.array([v['time'] for v in options])<=np.array(record['meta']['deadline'])[:,None]
    d=np.array([v['d'] for v in record['flows']])
    cap=np.array([v['b'] for v in record['flows']])@incidence.T
    x=np.linspace(0,.11,1101)
    y=[min(1.,np.min(1+(k*cap-np.cumsum(d,axis=1))/d.sum(1)[:,None])) for k in x]
    a.plot(x,y,color=color,linestyle=style,lw=1.55,label=f"{calendar.month_name[m]}   {record['eta']:.4f}")
    a.scatter(record['eta'],.8,marker=marker,s=19,color=color,zorder=4)
a.axhline(.8,color=grey,lw=.8,ls='-.')
label(a,(.108,.8),'Target',(0,-9),grey,'right')
a.set(xlabel='Fraction of capacity remaining',ylabel='Attainable share',ylim=(-.02,1.055),xlim=(-.001,.111),
      xticks=[0,.025,.05,.075,.1])
a.set_title('(a) Capacity needed for 80% service')
key(a,'lower right')
t=np.array(case(1)['detail']['benders0']['trace'],float)
b.step(t[:,0],t[:,1],where='post',color=navy,lw=1.65,label='Master lower bound')
b.plot(t[:,0],t[:,2],ls='--',marker='s',mfc='white',color=clay,ms=5,lw=1.5,label='Best feasible cost')
b.scatter(t[-2:,0],t[-2:,1],color=navy,s=12,zorder=4)
b.fill_between([20.55,21.45],t[-2,1],t[-2,2],color='#f4dfd4',zorder=-1)
b.set(xlabel='Master iteration',ylabel='Cost index',ylim=(-.024,1.02),xlim=(.6,22.8),xticks=[1,5,10,15,20,22])
b.set_title('(b) January convergence')
label(b,(21,.892),'First feasible   0.892',(-6,0),clay,'right')
label(b,(21,t[-2,1]),'0.052',(-3,9),navy,'right')
label(b,(21,.51),'Gap   0.840',(-6,0),grey,'right')
key(b,'center left')
export(fig,'envelope')

fig,(a,b)=canvas(3.08)
for ax in a,b:
    ax.set(yticks=index,yticklabels=months,ylim=(11.65,-2.65))
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
need=summary.actual*.8
a.hlines(index,summary.delivery,need,color=clay,lw=1.7)
a.scatter(need,index,marker='s',s=28,facecolor='white',edgecolor=clay,label='Required',zorder=3)
a.scatter(summary.delivery,index,s=12,color=navy,label='Delivered',zorder=4)
label(a,((need[8]+summary.delivery[8])/2,8),f'Gap   {summary.short[8]:.3f}',(0,-10),clay,'center')
a.set(xlim=(-.15,6.8),xticks=range(7),xlabel='Short tons')
a.set_title('(a) Evaluation volumes')
key(a,'upper center',2)
assert np.allclose(summary.intensity[1:],summary.observed_intensity[1:])
pool=summary.kg.sum()/summary.delivery.sum()
b.axvline(pool,color=grey,ls='--',lw=.9,ymax=.84)
b.scatter(summary.intensity[1:],index[1:],s=19,color=green,label='Both periods',zorder=4)
b.scatter(summary.intensity[0],0,s=24,facecolor='white',edgecolor=navy,label='Planning only',zorder=4)
label(b,(pool,0),f'Pooled   {pool:.2f}',(4,0),grey)
label(b,(summary.intensity[11],11),f'{summary.intensity[11]:.1f}',(-6,0),green,'right')
b.set(xlim=(0,410),xticks=[0,100,200,300,400],xlabel='Kilograms per delivered short ton')
b.set_title('(b) Emission intensity')
key(b,'upper center',2)
export(fig,'delivery')

fig,(a,b)=canvas(2.65,(.9,1.1))
items=pd.read_csv(OUT/'tables/items.csv').query('group=="annual"')
shares=items.groupby(pd.cut(items['rank'],[0,1/3,2/3,1]),observed=True)[['ratio','fair']].mean()
a.vlines([1,2,3],shares.ratio,shares.fair,color='#91a9b7',lw=2.5)
for name,color,marker,field in [('Initial allocation',navy,'o','ratio'),('Maximin allocation',clay,'s','fair')]:
    a.scatter([1,2,3],shares[field],color=color,marker=marker,s=22,label=name,zorder=4)
    for i,value in enumerate(shares[field]):
        up=(value>=shares.iloc[i].max())
        label(a,(i+1,value),f'{value:.3f}',(0,9 if up else -10),color,'center')
a.set(ylabel='Mean individual share',xlim=(.45,3.55),xticks=[1,2,3],xticklabels=['First','Middle','Last'],
      ylim=(.27,1.085),yticks=[.4,.6,.8,1.],xlabel='Release group')
a.set_title('(a) Service by release order')
key(a,'lower right')
policies=pd.read_csv(OUT/'tables/bench.csv').set_index('method')
positions={'Nominal':(4,3),'Robust':(-5,4),'Zheng':(5,3),'Lee':(1,7),'Zhang':(5,-3),
           'Filom':(-5,3),'Zhou':(4,-4),'Ding':(-2,-8),'Zhu':(-6,0)}
for name,shift in positions.items():
    row=policies.loc[name.lower()]
    color=clay if name=='Robust' else navy
    b.scatter(row.delivery,row.met,marker='D' if name in ('Nominal','Robust') else 'o',s=21,color=color)
    label(b,(row.delivery,row.met),name,shift,color,'right' if shift[0]<0 else 'left')
b.set(xlabel='Delivered short tons',ylabel='Targets met out of 64',xlim=(7.8,18.45),ylim=(20,51),xticks=[8,10,12,14,16,18])
b.set_title('(b) Initial bookings by rule')
export(fig,'tradeoff')

matched=pd.read_csv(OUT/'tables/matched.csv')
matched['met']=matched.short<1e-7
outcomes=matched.groupby(['preference','rule'])[['met','delivery','short','kg']].sum()
fig,(a,b)=canvas(1.86,grid='x')
for ax,field,title,limits in [(a,'met','(a) Targets met out of 64',(19,39)),
                              (b,'delivery','(b) Delivery in short tons',(5,19.4))]:
    for i,pref in enumerate(['early','late']):
        left=outcomes.loc[(pref,'nominal'),field]
        right=outcomes.loc[(pref,'robust'),field]
        offset=.075 if field=='delivery' else 0
        ax.plot([left,right],[i-offset,i+offset],lw=1.7,color=grey)
        for k,(value,colour,marker,name) in enumerate([(left,navy,'o','Nominal'),(right,clay,'s','Robust')]):
            dy=(2*k-1)*offset
            ax.scatter(value,i+dy,s=26,c=colour,marker=marker,label=name if i==0 else None,zorder=4)
            word=f'{value:.0f}' if field=='met' else f'{value:.3f}'
            label(ax,(value,i+dy),word,(6 if k else -6,0),colour,'left' if k else 'right')
    ax.set(xlim=limits,ylim=(1.46,-.99),yticks=[0,1],yticklabels=['Earlier','Later'])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.set_title(title)
    key(ax,'upper center',2)
a.set_xticks([20,25,30,35])
b.set_xticks([6,9,12,15,18])
export(fig,'preference')

monthly=pd.read_csv(OUT/'tables/monthly_change.csv')
matched['month']=matched.id.str[:2].astype(int)
volume=matched.pivot_table(index='month',columns=['rule','preference'],values='delivery',aggfunc='sum')
gain=volume.robust-volume.nominal
fig,(a,b)=canvas(2.6,grid='x')
for ax in a,b:
    ax.set(yticks=index,yticklabels=months,ylim=(11.65,-1.82),xlabel='Change in delivered short tons')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.axvline(0,lw=.8,color=grey)
    ax.grid(axis='y',color=faint,lw=.4)
a.barh(index,monthly.improvement,height=.59,color=navy)
a.set(xlim=(-.3,5.85),xticks=[0,1,2,3,4,5])
a.set_title('(a) Initial bookings')
for i in [2,8,10,11]:
    value=monthly.improvement[i]
    label(a,(max(0,value),i),f'{value:+.3f}',(4,0),navy)
b.hlines(index,gain.early,gain.late,lw=1.2,color='#94aab5')
b.scatter(gain.early,index,s=24,facecolor='white',edgecolor=clay,marker='s',label='Earlier',zorder=4)
b.scatter(gain.late,index,s=12,color=green,label='Later',zorder=5)
b.set(xlim=(-.43,1.05),xticks=[-.3,0,.3,.6,.9])
b.set_title('(b) Common arrival preferences')
key(b,'upper right',2)
export(fig,'monthly')

june=case(6)
options=june['meta']['options']
start=june['meta']['at']
cutoffs=np.array(june['meta']['deadline'])
own=min(v['time'] for v in options if v['mode']=='incumbent')
partner=min(v['time'] for v in options if v['mode']=='partner')
loads=np.array([r['d'] for r in june['flows']])
usable=cutoffs>=own
capacity=(loads[:,usable].sum(1)/loads.sum(1)).min()
variants=pd.read_csv(OUT/'tables/variants.csv').query('id=="06-00"').set_index('case')
assert abs(capacity-variants.loc['24partner','ceiling'])<1e-8
fig,(a,b)=canvas(2.45,(1.06,.94))
clock=lambda z:f'{int(z//60%24):02d}:{int(z%60):02d}'
a.step(np.r_[start,cutoffs,cutoffs[-1]+55],np.r_[0,np.arange(1,7),6],where='post',lw=1.65,color=navy)
a.scatter(cutoffs,np.arange(1,7),s=16,color=navy,zorder=3)
for time,word,colour,height in [(partner,'Partner',green,5.5),(own,'Own flight',clay,1.35)]:
    a.axvline(time,color=colour,lw=1,ls='--')
    label(a,(time,height),word+'\n'+clock(time),(4,0),colour)
a.fill_between([cutoffs[0],own],0,3,facecolor='#f8e8db',zorder=-1)
a.set(ylabel='Number of loads due',ylim=(-.15,6.35),yticks=[0,1,2,3,4,5,6], xlim=(start,cutoffs[-1]+55),
      xticks=[start,258120-360,258120,258480,258837],xticklabels=['17:57','00:00','06:00','12:00','17:57'],xlabel='Time at origin')
a.set_title('(a) First arrivals and deadlines')
levels=[summary.loc[5,'ceiling'],variants.loc['extra_outage','ceiling'],capacity,variants.loc['48partner','ceiling']]
names=['All services, 24 hours','One flight lost, nominal loads','No partner, 24 hours','No partner, 48 hours']
b.grid(False)
for i,(name,value) in enumerate(zip(names,levels)):
    colour=green if value>=.8 else clay
    b.barh(i,value,height=.24,color=colour)
    b.text(0,i-.34,name,va='center',fontsize=9,color=navy)
    label(b,(value,i),f'{100*value:.2f}%' if i==2 else f'{100*value:.0f}%',(4,0),colour)
b.set(xlim=(0,1.29),ylim=(3.4,-.72),yticks=[],xticks=[])
b.spines[['bottom','left']].set_visible(False)
b.set_title('(b) Maximum service share')
export(fig,'bottleneck')
