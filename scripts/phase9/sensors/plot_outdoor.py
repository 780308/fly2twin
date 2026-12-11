"""Render fixed-coordinate trajectory gaps and the measured LiDAR footprint."""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from outdoor_rtk import WORK, VIEWS


def main(run,out):
    r=json.loads((run/'outdoor_align_001/results.json').read_text())['RTK']
    with (run/'outdoor_rtk_001/fixed_trajectory.csv').open() as f:
        rows=list(csv.DictReader(f))
    views={v['name']:np.asarray(v['c2w'])[:3,3] for v in json.loads(VIEWS.read_text())}
    p=np.array([views[a['name']] for a in rows])
    v=r['scale']*p@np.array(r['rotation']).T+r['translation']
    enu=np.array([[float(a[k]) for k in ('east','north')] for a in rows])
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    ax=axes[0]
    ax.plot(*enu.T,c='#124353',lw=2,label='RTK antenna')
    ax.scatter(*v[:,:2].T,s=12,c='#d48828',label='Aligned S80 camera')
    for i in [0,7,8,63,79]:
        ax.plot([v[i,0],enu[i,0]],[v[i,1],enu[i,1]],c='0.5',lw=1)
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.set(xlabel='East (m)',ylabel='North (m)',title='Camera centres and synchronized RTK')
    ax.legend(loc='best',fontsize=9)
    ax=axes[1]
    with np.load(run/'outdoor_map_002/traversability_map.npz') as d:
        g=d['state'].copy();g[d['center_candidate']]=3
        o=d['origin']; step=float(d['resolution'])
    ax.imshow(g.T,origin='lower',interpolation='nearest',cmap=ListedColormap(['#e7e8e6','#b7d5dc','#72564c','#007b65']),
         extent=[o[0],o[0]+g.shape[0]*step,o[1],o[1]+g.shape[1]*step],vmin=0,vmax=3)
    ax.set(title='LiDAR map in the gravity-aligned solver frame',xlabel='Local x (m)',ylabel='Local y (m)')
    ax.text(.02,.02,'Grey: unknown   Blue: free\nBrown: occupied   Green: candidate centre',transform=ax.transAxes,fontsize=8,
            bbox=dict(facecolor='white',alpha=.92,edgecolor='none'))
    fig.savefig(out,dpi=140);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(Path(os.environ.get('FLY2TWIN_PHASE9_WORK', WORK/'phase9_20261211')),p.parse_args().out)
