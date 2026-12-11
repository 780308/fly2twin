"""Draw both map authorities and the paired native PhysX path."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def main(a):
    with np.load(a.strict) as old, np.load(a.engineering) as new:
        grids=[old["state_2d"],new["state_2d"].copy()]
        extent=[float(new["grid_origin_m"][0]),0.,float(new["grid_origin_m"][1]),0.]
        cell=float(new["resolution_m"])
        extent[1]=extent[0]+cell*grids[0].shape[0]
        extent[3]=extent[2]+cell*grids[0].shape[1]
        grids[1][(grids[1]==0)&(grids[0]<0)]=2
    paths=[np.array(json.loads(p.read_text())["waypoints_xy_m"]) for p in (a.strict_route,a.route)]
    with a.trajectory.open() as f:
        xy=np.array([[float(r["x_m"]),float(r["y_m"])] for r in csv.DictReader(f)])
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.7),layout="constrained")
    palette=["#d4dbe0","#edf0e2","#44434e","#58a899"]
    cmap=ListedColormap(palette)
    norm=BoundaryNorm([-1.5,-.5,.5,1.5,2.5],cmap.N)
    for ax,m,route,title in zip(axes,grids,paths,("Strict map · 0.973 m planned","Engineering map · 1.534 m planned")):
        ax.imshow(m.T,origin="lower",extent=extent,cmap=cmap,norm=norm,interpolation="nearest")
        ax.set(xlabel="World X (m)",ylabel="World Y (m)",xlim=(-2.15,.08),ylim=(-1.55,.5),aspect="equal",title=title)
        ax.plot(*route.T,color="#234884",lw=2.1,ls="--")
        ax.scatter(*route[[0,-1]].T,color="#234884",s=24,zorder=5)
    axes[1].plot(*xy.T,color="#f08b33",lw=2.2,label="T0/T2 actual · 1.517 m")
    axes[1].legend(loc="lower right",framealpha=1)
    handles=[Patch(fc=color,label=label) for color,label in zip(palette,("Unknown","Existing free","Occupied","New measured free"))]
    handles.append(Line2D([0],[0],color="#234884",ls="--",label="Planned route"))
    fig.legend(handles=handles,ncol=5,loc="outside lower center",frameon=False)
    fig.savefig(a.out,dpi=175)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("strict","engineering","strict-route","route","trajectory","out"):
        p.add_argument("--"+key,required=True,type=Path)
    main(p.parse_args())
