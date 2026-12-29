"""Plot the held-out room's first eligible rank and corresponding missing-depth fractions."""
from pathlib import Path
import argparse
import csv
from statistics import median

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
DARK='#102f43'
GREY='#637887'
GREEN='#007b74'
RUST='#b34b26'
BG='#faf9f4'


def draw(path,output):
    with path.open() as source:
        data=[r for r in csv.DictReader(source) if r['arm']=='M90']
    assert len(data)==40 and sorted(r['id'] for r in data)==[r['id'] for r in data]
    fig,axes=plt.subplots(2,1,figsize=(12,8),facecolor=BG)
    fig.subplots_adjust(top=.795,bottom=.156,left=.08,right=.97,hspace=.54)
    def f(size):
        return FontProperties(fname=FONT,size=size)
    def title(y,words,size,color):
        fig.text(.06,y,words,fontproperties=f(size),color=color)
    title(.933,'King’s Hall    /    为什么前五张图里找不到近邻？',22,DARK)
    title(.879,'独立确认 40 个低位查询，图库 96 个机位。合格参考图同时满足距离 ≤0.50 m、旋转 ≤30°。',13,GREY)
    x=range(40)
    for i,(ax,keys,labels) in enumerate(zip(axes,[('w_eligible_rank','eligible_rank'),('top_missing','eligible_missing')],
                [('W 原世界','M90 网格'),('M90 排名首位','M90 首个合格')])):
        ax.set_facecolor('white')
        for k in range(4):
            if k%2:
                ax.axvspan(10*k-.5,10*k+9.5,color='#eef2f2',zorder=0)
            ax.text((k+.5)/4,-.125,'confirm'+str(k),ha='center',va='center',transform=ax.transAxes,color=GREY,fontsize=11)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis='both',length=0,labelcolor=GREY,pad=7)
        ax.grid(axis='y',color='#d2dbdf',lw=.55)
        ax.set_xlim(-.55,39.55)
        ax.set_xticks([])
        if i==0:
            ax.set_ylim(98,-3)
            ax.set_yticks([1,20,40,60,80,96])
            ax.axhspan(.5,5.5,color='#a5dfce',alpha=.5)
            ax.text(39.3,8,'前五',fontproperties=f(9),color=GREEN,ha='right',va='top')
        else:
            ax.set_ylim(-.022,.50)
            ax.set_yticks([0,.1,.2,.3,.4,.5])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        y,z=[[float(r[k]) for r in data] for k in keys]
        ax.vlines(x,y,z,color='#a9bac3',lw=1)
        ax.set_title(['首个合格参考图的名次，越靠上越好','同一查询下两张网格参考图的缺测率'][i],
                     loc='left',fontproperties=f(13),color=DARK,pad=14)
        handles=[]
        for values,label,color,symbol in zip([y,z],labels,[GREEN,RUST],['o','D']):
            ax.scatter(x,values,color=color,s=27,marker=symbol,zorder=4)
            score=f'{median(values):.0f}' if not i else f'{median(values):.2%}'
            handles.append(Line2D([],[],marker=symbol,color=color,ls='',label=label+'  中位 '+score))
        ax.legend(handles=handles,frameon=False,ncols=2,loc='lower right',bbox_to_anchor=(1,1.01),
                  prop=f(11),labelcolor=DARK,handletextpad=.25,borderaxespad=.25)
    title(.054,'下图分母为各参考机位原世界首交有效像素。同一机位可被多个查询选中。四条路线各 10 帧，按原序绘制。',11,GREY)
    plt.savefig(output,dpi=155,facecolor=BG)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('output',type=Path)
    draw(**vars(parser.parse_args()))
