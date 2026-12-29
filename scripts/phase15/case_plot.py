"""Plot real RGB pairs and a deterministic subsample of the sealed bidirectional checks."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from scripts.phase12.runtime import read, sha

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
INK='#122f40'
MUTED='#4d6777'
GOOD='#00ffcf'
BAD='#ff9d33'
PAPER='#faf9f4'


def plot(base,folder,where):
    rows=read(folder/'cases.json')['cases']
    w,h=1784,1364
    fig=plt.figure(figsize=(w/100,h/100),dpi=100,facecolor=PAPER)
    ax=fig.add_axes((0,0,1,1))
    ax.set_xlim(0,w)
    ax.set_ylim(h,0)
    ax.axis('off')
    def text(x,y,value,size=14,color=INK,**kwargs):
        ax.text(x,y,value,fontproperties=FontProperties(fname=FONT,size=size),
                color=color,va='center',**kwargs)
    text(45,45,'参考图在前五，哪些对应能支持位姿？',26)
    text(46,94,'ICL 旧 confirm2   /   18 cm   /   原图 640 × 480   /   固定 M90 前五，LoFTR 匹配，M90 光轴深度求解',15,MUTED)
    for j,(name,title) in enumerate([('segment2_recovery','恢复定位'),('persistent','五对均无解')]):
        data=rows[name]
        a=data['attempt']
        qi,gi=data['query'],data['gallery']
        y=172+566*j
        text(46,y-28,'查询   '+qi+'    ·    原世界 W',16)
        text(715,y-28,'参考   '+gi+'    ·    网格 A，第 '+str(data['rank'])+' 位',16)
        offsets=[46,715]
        for pos,root,ident in zip(offsets,[base/'capture/confirm/data',base/'observe/dev/A_M90/gallery'],[qi,gi]):
            p=root/'rgb'/(ident+'.png')
            row=next(r for r in read(root/'manifest.json')['frames'] if r['id']==ident)
            assert sha(p)==(row['rgb_sha256'] if 'rgb_sha256' in row else row['sha256']['rgb'])
            rgb=np.asarray(Image.open(p).convert('RGB'))
            assert rgb.shape==(480,640,3)
            ax.imshow(rgb,extent=(pos-.5,pos+639.5,y+479.5,y-.5),interpolation='none',aspect='auto')
            for b in (1,2,3):
                ax.plot([pos+160*b]*2,[y,y+479],lw=.65,ls='--',color='white',alpha=.56)
                ax.plot([pos,pos+639],[y+120*b]*2,lw=.65,ls='--',color='white',alpha=.56)
        with np.load(folder/(name+'.npz')) as raw:
            xy,good,reason=map(lambda k:raw[k],('xy','good','reason'))
        assert (reason==0).sum()==a['judged'] and good.sum()==a['correct']
        for color,mask in [(BAD,(reason==0)&~good),(GOOD,good)]:
            ix=np.flatnonzero(mask)
            for i in ix[np.linspace(0,len(ix)-1,min(12,len(ix)),dtype=int)]:
                u,v,r,s=xy[i,:4]
                xs,ys=[u+offsets[0],r+offsets[1]],[v+y,s+y]
                ax.plot(xs,ys,color='#11202b',alpha=.4,lw=1.8)
                ax.plot(xs,ys,color=color,alpha=.9,lw=.85)
                ax.scatter(xs,ys,color=color,s=24,alpha=.97,edgecolors='#122f40',linewidths=.7,zorder=4)
        left=1393
        text(left,y+27,title,22,'#007968' if not j else '#ad4600')
        text(left,y+90,'正确对应 / 可判定',14,MUTED)
        text(left,y+135,f"{a['correct']:,} / {a['judged']:,}",23)
        text(left,y+188,f"正确对应分布在 {a['q_cells']} / 16 格",15)
        text(left,y+248,'可用图库深度 / 保留对应',14,MUTED)
        text(left,y+288,f"{a['depth']:,} / {a['matches']:,}",20)
        text(left,y+348,'RANSAC 内点 / 最低要求',14,MUTED)
        text(left,y+390,f"{a['ransac_inliers']:,} / {max(12,math.ceil(.25*a['depth'])):,}",20)
        if j==0:
            text(left,y+453,f"精化 {a['inliers']:,}  ·  误差 {data['t']*100:.2f} cm",15,'#007968')
        else:
            text(left,y+453,'内点比例不足，未进入精化',15,'#ad4600')
    for pos,col,label in [(46,GOOD,'双向投影正确'),(320,BAD,'可判定但错误')]:
        ax.add_patch(Rectangle((pos,1254),27,13,facecolor=col,edgecolor=INK,lw=.6))
        text(pos+40,1260,label,15)
    text(604,1260,'每类按保留顺序等距展示 12 条，未知不画。右侧数字统计该候选全部对应。',15,MUTED)
    text(46,1312,'双向残差各 ≤3 px 且通过两端首交可见性检查。RANSAC 要求 ≥12 个内点、占比 ≥25%。格数按查询端统计。',15,MUTED)
    where.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(where,dpi=110,facecolor=PAPER)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('base','folder','where'):
        parser.add_argument(key,type=Path)
    plot(**vars(parser.parse_args()))
