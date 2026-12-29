"""Draw locked optical centres and headings, with a separate inset for the other component."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from scripts.phase12.runtime import read,sha


def plot(selection,out):
    check=read(selection/'seal.json')['products_sha256']
    for name in ('selected_sites.json','budgets.json'):
        assert sha(selection/name)==check[name]
    info=read(selection/'primary/input.json')
    chosen=read(selection/'selected_sites.json')
    budgets=read(selection/'budgets.json')
    path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font=FontProperties(fname=path) if path.is_file() else FontProperties()
    rows=info['sites']
    cam=np.array([r['low']['c2w'] for r in rows])
    xy=cam[:,:2,3]
    aim=cam[:,:2,2]
    scouts={r['id'] for r in info['scouts']}
    pilot=np.array([r['high']['id'] in scouts for r in rows])
    assert pilot.sum()==72
    fig,axes=plt.subplots(2,3,figsize=(13,9.7),facecolor='#faf9f5')
    fig.subplots_adjust(left=.045,right=.995,top=.84,bottom=.071,wspace=.13,hspace=.29)
    ink,teal,orange='#183441','#02746d','#c77812'
    fig.text(.046,.938,'同一间客厅，36 个低位观测选在哪里？',fontsize=23,color=ink,fontproperties=font)
    fig.text(.048,.899,'ICL  ·  18 cm 低位光心与朝向  /  世界坐标（米）  /  右下角放大独立小区域，坐标另标',fontsize=12,color='#446873',fontproperties=font)
    for ax,group in zip(axes.flat,('M36','G36','T36','R36_13','R36_37','R36_73')):
        selected=np.array([r['site'] in chosen[group] for r in rows])
        assert selected.sum()==36 and not np.any(pilot&selected)
        mini=ax.inset_axes([.655,.045,.30,.30])
        for a,main in [(ax,True),(mini,False)]:
            local=xy[:,0]<0 if main else xy[:,0]>0
            for keep,c,sz in [(~pilot,'#ccd7db',10),(pilot,orange,19)]:
                a.scatter(*xy[keep&local].T,c=c,s=sz,linewidths=.25,edgecolors='white',zorder=2)
            active=selected&local
            if active.any():
                a.quiver(*xy[active].T,*aim[active].T,angles='xy',scale_units='xy',scale=13 if main else 21,
                         width=.007 if main else .022,color=teal,pivot='tail',zorder=3)
            a.set_aspect('equal')
            a.set_facecolor('#ffffff' if main else '#f3f7f6')
            a.set(xlim=(-2.28,-.98) if main else (1.64,1.99),ylim=(-1.72,-.42) if main else (-1.25,-.90))
            a.set_xticks([-2.1,-1.8,-1.5,-1.2] if main else [1.7,1.9])
            a.set_yticks([-1.6,-1.3,-1.,-.7] if main else [-1.2,-1.])
            a.tick_params(labelsize=8 if main else 7,colors='#55727e',length=0,pad=3)
            a.grid(alpha=.4,color='#cfdbdf',linewidth=.6)
            a.set_axisbelow(True)
            for s in a.spines.values():
                s.set_color('#cedcdd')
        mini.xaxis.tick_top()
        mini.text(.5,1.31,f"{(selected&(xy[:,0]>0)).sum()} / 36",transform=mini.transAxes,ha='center',color=teal,fontsize=9)
        ax.set_title(group.replace('_','  ·  seed '),loc='left',fontweight='bold',fontsize=14,color=ink,pad=8)
        ax.text(.99,1.026,f"换高 {budgets[group]['height_switches']} 次",transform=ax.transAxes,
                fontsize=10,fontproperties=font,color='#48636c',ha='right')
    handles=[Line2D([0],[0],marker=marker,linestyle='',color=c,label=text,markersize=8) for marker,c,text in
             [('o',orange,'72 个先采高位站'),('o','#c7d4db','290 个候选站'),('>',teal,'选中的 36 个低位站与镜头朝向')]]
    fig.legend(handles=handles,loc='lower center',ncols=3,frameon=False,prop=font,bbox_to_anchor=(.5,.004))
    fig.savefig(out,dpi=145)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('selection',type=Path)
    p.add_argument('out',type=Path)
    plot(**vars(p.parse_args()))
