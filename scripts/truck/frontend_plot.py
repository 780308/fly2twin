"""Plot A/B/D in a shared coordinate plane and show the source views at the three GLOMAP jumps."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    traces={}
    for label in ('A','B','D'):
        folder=a.work/'data/prepared'/label
        with np.load(folder/'cameras.npz') as c:
            poses=c['c2w']
        xyz=poses[:,:3,3]
        if label=='A':
            center=xyz.mean(0)
            axes=np.linalg.svd(xyz-center,full_matrices=False)[2][:2]
        else:
            sim=json.loads((a.work/'truck'/f'{label}_sfm'/f'{label}_to_A.json').read_text())
            xyz=sim['scale']*xyz @ np.array(sim['rotation']).T +sim['translation']
        direction=poses[:,:3,2]
        angle=np.degrees(np.arccos(np.clip(np.sum(direction[1:]*direction[:-1],axis=1),-1,1)))
        traces[label]=((xyz-center) @ axes.T,angle)
    colors={'A':'#345a87','B':'#bb492b','D':'#167d65'}
    fig=plt.figure(figsize=(13,9.3),layout='constrained')
    gs=fig.add_gridspec(3,6,height_ratios=(1.45,.85,.62))
    locations=np.vstack([xy for xy,_ in traces.values()])
    ll=locations.min(0)-.35;hh=locations.max(0)+.35
    jumps=[69,109,226]
    for col,(label,(xy,_)) in enumerate(traces.items()):
        ax=fig.add_subplot(gs[0,2*col:2*col+2]);ax.set_aspect('equal')
        ax.set_xlim(ll[0],hh[0]);ax.set_ylim(ll[1],hh[1])
        if label!='A':
            reference=traces['A'][0]
            ax.plot(*reference.T,color='#c0c5cc',lw=2.3,label='A reference')
        ax.plot(*xy.T,color=colors[label],lw=1.6,label=label)
        ax.scatter(*xy[0],s=42,marker='s',color='black',zorder=4)
        ax.scatter(*xy[-1],s=42,marker='x',color='black',zorder=4)
        if label=='B':
            for j in jumps:
                ax.plot(*xy[j-1:j+1].T,color='#5e2449',lw=3.2)
        ax.set_title({'A':'A   published SfM','B':'B   GLOMAP','D':'D   incremental COLMAP'}[label],loc='left')
        ax.grid(alpha=.14);ax.set_xlabel('A working units, principal axis 1')
        if col==0:ax.set_ylabel('Principal axis 2')
    ax=fig.add_subplot(gs[1,:])
    for label in ('B','A','D'):
        angles=traces[label][1];ax.plot(np.arange(1,len(angles)+1),angles,label=label,
            color=colors[label],ls='--' if label=='D' else '-',lw=1.4)
    for i,j in enumerate(jumps):
        ax.annotate(f'{j} → {j+1}',(j,traces['B'][1][j-1]),xytext=(5,2),textcoords='offset points',size=9)
    ax.set(xlim=(0,252),ylim=(-5,184),xlabel='First frame of adjacent pair',ylabel='Optical-axis turn (degrees)')
    ax.grid(alpha=.18);ax.legend(loc='center right',ncols=3)
    files=json.loads((a.work/'data/prepared/A/manifest.json').read_text())['frames']
    for i,n in enumerate([k for j in jumps for k in (j,j+1)]):
        ax=fig.add_subplot(gs[2,i]);ax.axis('off')
        with Image.open(files[n-1]['path']) as im:ax.imshow(im.resize((320,179)))
        ax.set_title(f'Frame {n}',size=10)
    fig.suptitle('Truck camera paths aligned to A using training centres; all 251 RGB views retained',fontsize=15)
    fig.savefig(a.output,dpi=150,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
