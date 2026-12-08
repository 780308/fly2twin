"""Plan Phase VI local experiments on measured ground from Phase II/V, in metres."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from near_floor import refine

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT.parent / 'fly2twin_work'
HISTORY = ROOT / 'study/phase2/2026-12-01/M6_navigation/plan_routes.py'
spec = importlib.util.spec_from_file_location('historical_routes', HISTORY)
routes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routes)
RADIUS = .134
MARGIN = .05 + .1 / np.sqrt(2)
FINE = .02
SAMPLE = .005


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class Field:
    """2 cm centres on unchanged measured 10 cm cells, with analytic continuous edges."""
    def __init__(self, state, origin, fixtures=(), reserve=.012):
        self.origin = np.asarray(origin[:2])
        self.state = state
        self.reserve = reserve
        padded = np.pad(state, 1, constant_values=-1)
        self.bad = self.origin + (np.argwhere(padded != 0)-.5)*.1
        self.tree = cKDTree(self.bad)
        self.fixtures = fixtures
        fine = np.repeat(np.repeat(state == 0, 5, axis=0), 5, axis=1)
        self.clear = ndimage.distance_transform_edt(fine)*FINE - FINE/np.sqrt(2)
        if fixtures:
            ii,jj=np.ogrid[:fine.shape[0],:fine.shape[1]]
            for box in fixtures:
                dx=np.maximum(np.abs(self.origin[0]+(ii+.5)*FINE-box['center'][0])-box['size'][0]/2,0)
                dy=np.maximum(np.abs(self.origin[1]+(jj+.5)*FINE-box['center'][1])-box['size'][1]/2,0)
                self.clear=np.minimum(self.clear,np.hypot(dx,dy))
        self.allowed = self.clear >= RADIUS + MARGIN + reserve
        self.labels,n=ndimage.label(self.allowed)
        self.sizes=np.bincount(self.labels.ravel(),minlength=n+1)[1:]

    def xy(self, ij):
        return self.origin + (np.asarray(ij)+.5)*FINE

    def ij(self, xy):
        return np.floor((np.asarray(xy)-self.origin)/FINE).astype(int)

    def distances(self, xy):
        pts=np.atleast_2d(xy)
        # Candidate balls contain every square potentially closer than the nearest centre.
        dist,_=self.tree.query(pts)
        items=self.tree.query_ball_point(pts, dist+.1/np.sqrt(2)+1e-8)
        result=np.array([np.linalg.norm(np.maximum(abs(self.bad[idx]-p)-.05,0),axis=1).min()
                         for idx,p in zip(items,pts)])
        for box in self.fixtures:
            gap=np.maximum(abs(pts-np.asarray(box['center'][:2]))-np.asarray(box['size'][:2])/2,0)
            result=np.minimum(result,np.linalg.norm(gap,axis=1))
        return result

    def segment(self,a,b):
        d=np.linalg.norm(np.asarray(b)-a)
        n=max(1,math.ceil(d/SAMPLE))
        return float(self.distances(np.linspace(a,b,n+1)).min()-d/(2*n)-RADIUS)

    def path(self,a,b):
        if self.segment(a,b)>=MARGIN+self.reserve:
            return [list(a),list(b)]
        dense=routes.astar(self.allowed,tuple(self.ij(a)),tuple(self.ij(b)))
        if not dense:
            return []
        points=[np.asarray(a),*self.xy(dense),np.asarray(b)]
        out=[points[0]]; i=0
        while i<len(points)-1:
            for j in range(len(points)-1,i,-1):
                if self.segment(points[i],points[j])>=MARGIN+.002:
                    if np.linalg.norm(points[j]-out[-1])>1e-8:
                        out.append(points[j])
                    i=j
                    break
            else:
                return []
        return np.asarray(out).tolist()


def rectangle(field):
    # Largest axis-aligned rectangle fully contained in the largest connected component.
    mask=field.labels==np.argmax(field.sizes)+1
    cells=np.argwhere(mask)
    lo,hi=cells.min(0),cells.max(0)+1
    sub=mask[lo[0]:hi[0],lo[1]:hi[1]]
    best=(0,None)
    for left in range(len(sub)):
        rows=np.ones(sub.shape[1],bool)
        for right in range(left,len(sub)):
            rows &= sub[right]
            cuts=np.diff(np.r_[False,rows,False].astype(int))
            for a,b in zip(np.where(cuts==1)[0],np.where(cuts==-1)[0]-1):
                dx,dy=right-left,b-a
                score=dx*dy if min(dx,dy)>=2 else 0
                if score>best[0]:
                    best=(score,np.array([[left,a],[right,a],[right,b],[left,b]])+lo)
    if best[1] is None: raise ValueError('No safe noncollinear rectangle')
    return field.xy(best[1]).tolist()


def add_case(collection, field, name, xy, **extra):
    distances=[field.segment(a,b) for a,b in zip(xy,xy[1:])]
    if not distances or min(distances)<MARGIN:
        raise ValueError((name,distances))
    arr=np.array(xy)
    collection.append(dict(id=name,waypoints_xy_m=arr.tolist(),
        planned_length_m=float(np.linalg.norm(np.diff(arr,axis=0),axis=1).sum()),
        planned_envelope_clearance_lower_m=min(distances),fixture_boxes=list(field.fixtures),**extra))


def detour(field, plane):
    cells=np.argwhere(field.labels==np.argmax(field.sizes)+1)
    rng=np.random.default_rng(20261208)
    # Choose pairs with an initially safe line, then place an explicit small box to its side.
    # The physical box and the full forbidden clearance envelope must invalidate the line.
    xy=field.xy(cells); sample=xy[rng.choice(len(xy),min(120,len(xy)),replace=False)]
    pairs=sorted([(np.linalg.norm(b-a),i,j) for i,a in enumerate(sample) for j,b in enumerate(sample[i+1:],i+1)],reverse=True)
    for length,i,j in pairs[:700:7]:
        a,b=sample[i],sample[j]
        if length < .20 or field.segment(a,b)<MARGIN+.015: continue
        mid=(a+b)/2; direction=(b-a)/length
        for sign in [-1,1]:
            # The obstructed line crosses the clearance envelope. Fixtures need not occlude its centre.
            side=sign*np.array([-direction[1],direction[0]])
            for intrusion in [.055,.025]:
                center=mid+side*(RADIUS+MARGIN+.025-intrusion)
                ij=tuple(np.floor((center-field.origin)/.1).astype(int))
                if field.state[ij]!=0: continue
                z=float(center@plane[:2]+plane[2])
                fixture=dict(name='introduced_static_obstacle',center=[*center,z+.07],size=[.05,.05,.14])
                # Limit expensive re-plans to fixtures leaving both endpoints and A* reachability.
                trial=Field(field.state,field.origin,[fixture],field.reserve)
                ai,bi=tuple(trial.ij(a)),tuple(trial.ij(b))
                if trial.labels[ai]==0 or trial.labels[ai]!=trial.labels[bi]: continue
                direct=trial.segment(a,b)
                if direct>=MARGIN: continue
                path=trial.path(a,b)
                if len(path)>=3:
                    return trial,path,dict(unobstructed_direct_xy_m=[a.tolist(),b.tolist()],
                        blocked_direct_clearance_m=direct,injection='known before planning')
    raise ValueError('No physically admissible detour found')


def audit_mesh(collision,plane):
    report={}
    for kind in ('floor','obstacle'):
        v=collision[kind+'_v']; faces=collision[kind+'_f']; tri=v[faces]
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        lengths=np.linalg.norm(cross,axis=1)
        _,repeated=np.unique(np.sort(faces,axis=1),axis=0,return_counts=True)
        edges=np.sort(np.stack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]).reshape(-1,2),axis=1)
        _,cnt=np.unique(edges,axis=0,return_counts=True)
        item=dict(vertices=len(v),triangles=len(faces),degenerate=int((lengths<1e-10).sum()),
                  duplicate_faces=int(np.maximum(0,repeated-1).sum()),open_edges=int((cnt==1).sum()),
                  nonmanifold_edges=int((cnt>2).sum()))
        if kind=='floor':
            top=np.all(np.abs(tri[:,:,2]-(tri[:,:,:2]@plane[:2]+plane[2]))<1e-5,axis=1)
            item.update(support_top_triangles=int(top.sum()),upward_top=int((cross[top,2]>0).sum()))
        report[kind]=item
    return report


def run(scene, out, cache=None):
    out.mkdir(parents=True,exist_ok=False)
    s20=scene=='s20'
    hist=WORK/'phase2_20261201'/('m6_floor9_02' if s20 else 'm6_public_rgbd_01')
    archive=WORK/'phase5_20261208/p0_patrol_01/package' if s20 else hist/'occupancy_retry'
    occ=archive/'occupancy.npz'
    usd=archive/'scene.usdc' if s20 else hist/'isaac_scan_geometry/tum_scan_metric_navigation.usda'
    old=json.loads((hist/'path_tests/routes.json').read_text())
    g=np.load(occ); plane=g['floor_plane']; origin=g['grid_origin_m']
    if cache:
        layer=np.load(cache); h,f=layer['hit'],layer['free']
    else:
        h,f=refine(np.load(hist/'recording/rays.npz'),g)
    historical=np.load(archive/'traversability.npz')['state_2d'] if s20 else g['state_2d']
    support=(g['floor_evidence_frames']>=2)&(np.max(h[:,:,:3],axis=-1)>=2)
    measured=(h[:,:,3:10]>=2).any(axis=-1)
    clear=(f[:,:,3:10]>=3).all(axis=-1)
    state=np.full(historical.shape,-1,np.int8)
    state[(historical==0)&support&clear]=0
    state[(historical==1)|measured]=1
    field=Field(state,origin)
    np.savez_compressed(out/'costmap.npz',state_2d=state,grid_origin_m=origin,resolution_m=.1,
                        min_margin_m=MARGIN,envelope_radius_m=RADIUS,floor_plane=plane,
                        planner_center_pass=field.allowed,planner_spacing_m=FINE,
                        contact_layer_supported=support,near_floor_hits=h,near_floor_free=f)
    loop=rectangle(field)
    case=[]; reports={}
    past=json.loads((archive/'routes.json').read_text()) if s20 else old
    if s20:
        for entry in [past['loop'],*past['tests']]:
            if 'legs' in entry:
                xy=[p[:2] for leg in entry['legs'] for p in leg['reference_base_xyz_m']]
            else: xy=[p[:2] for p in entry.get('reference_base_xyz_m',[])]
            if len(xy)<2: continue
            low=min(field.segment(a,b) for a,b in zip(xy,xy[1:]))
            reports[entry['id']]=dict(minimum_envelope_clearance_lower_m=low,eligible=bool(low>=MARGIN))
    else:
        for i,entry in enumerate(old['routes'],1):
            xy=[pt[:2] for pt in entry.get('path_world_foot_xyz',[])]
            if len(xy)>1:
                low=min(field.segment(a,b) for a,b in zip(xy,xy[1:]))
                reports[entry.get('route_id',f'route_{i}')]=dict(minimum_envelope_clearance_lower_m=low,eligible=bool(low>=MARGIN))
    add_case(case,field,'closed_loop',loop+[loop[0]],terminal_yaw_rad=0.,start_yaw_rad=0.)
    edges=[(np.linalg.norm(np.asarray(b)-a),a,b) for a,b in zip(loop,loop[1:]+loop[:1])]
    _,aa,bb=max(edges,key=lambda edge:edge[0])
    add_case(case,field,'straight',[aa,bb])
    if s20: add_case(case,field,'turn',loop[:3])
    # Choose a distinct route along the measured component's tight feasible border.
    cells=np.argwhere(field.labels==np.argmax(field.sizes)+1)
    clear=field.clear[cells[:,0],cells[:,1]]
    tight=cells[clear<=np.percentile(clear,20)]
    extreme=tight[np.argmax(np.linalg.norm(tight-tight.mean(0),axis=1))]
    end=tight[np.argmax(np.linalg.norm(tight-extreme,axis=1))]
    narrow=field.path(*field.xy([extreme,end]))
    add_case(case,field,'narrow',narrow,description='edge route in the admissible measured component')
    alternate,path,details=detour(field,plane)
    add_case(case,alternate,'detour',path,**details)
    if not s20:
        # Separate physical positive control. The measured/map guard stays active;
        # the deliberate obstacle is inserted inside the known straight test lane.
        start=field.xy(extreme); target=field.xy(end)
        direction=(target-start)/np.linalg.norm(target-start)
        center=start+.18*direction
        z=float(center@plane[:2]+plane[2])
        case.append(dict(id='controlled_contact',kind='contact',waypoints_xy_m=[start.tolist()],
                         start_yaw_rad=float(np.arctan2(direction[1],direction[0])),
                         command_speed_m_s=.075,drive_duration_s=5.,expected_collider='Wall',
                         intentional_contact=True,fixture_boxes=[dict(name='Wall',center=[*center,z+.07],size=[.07,.07,.14])]))
    # Static rejection tests use the same map and search convention.
    rejected=[]; aidx=field.ij(loop[0]); ax=field.xy(aidx)
    for code,label in [(1,'occupied'),(-1,'unknown')]:
        candidates=np.argwhere(state==code)
        nearest=candidates[np.linalg.norm(origin[:2]+(candidates+.5)*.1-ax,axis=1).argsort()[:4]]
        for target in nearest:
            xy=origin[:2]+(target+.5)*.1
            result=bool(field.allowed[tuple(field.ij(xy))])
            assert not result
            rejected.append(dict(case=label,goal_ij=target.tolist(),goal_xy_m=xy.tolist(),state=code,admitted=result))
    # Seal across entire component, retaining start and goal in separate components.
    span=np.ptp(cells,axis=0); axis=int(np.argmax(span)); perp=1-axis
    amin,amax=cells[:,axis].min(),cells[:,axis].max()
    low=field.xy(cells[cells[:,axis].argmin()]); high=field.xy(cells[cells[:,axis].argmax()])
    center=field.xy((cells.min(0)+cells.max(0))/2)
    width=np.full(2,.04);width[perp]=float(span[perp]*FINE+1.0)
    seal=dict(name='test_seal',size=[*width,.14],center=[*center,float(center@plane[:2]+plane[2]+.07)])
    sealed=Field(state,origin,[seal])
    l,h=sealed.labels[tuple(sealed.ij(low))],sealed.labels[tuple(sealed.ij(high))]
    rejected.append(dict(case='sealed_dead_end',start_xy_m=low.tolist(),goal_xy_m=high.tolist(),fixture=seal,
                originally_connected=True,remaining_start_cells=int(sealed.sizes[l-1]) if l else 0,
                remaining_goal_cells=int(sealed.sizes[h-1]) if h else 0,admitted=bool(l and l==h)))
    assert not rejected[-1]['admitted']
    # Local, immutable source copy keeps the plan usable by an isolated container.
    source=out/('source'+usd.suffix)
    shutil.copyfile(usd,source)
    gravity=old['world_gravity']
    exp=dict(name=scene,scene=scene,source_layers=[source.name],costmap='costmap.npz',floor_plane_z=plane.tolist(),
             gravity_m_s2=gravity,cases=case)
    save(out/'experiment.json',exp)
    criteria=dict(scene=scene,resolution_m=.1,waypoint_grid_m=FINE,envelope_radius_m=RADIUS,
                  margin_m=MARGIN,plan_extra_m=field.reserve,near_floor_contact_band_m=[-.05,.025],
                  near_floor_clear_band_m=[.025,.20],z_resolution_m=.025,codes=[-1,0,1],
                  previous_counts=[int((historical==n).sum()) for n in [-1,0,1]],
                  revised_counts=[int((state==n).sum()) for n in [-1,0,1]],component_centres=sorted(field.sizes.tolist(),reverse=True),
                  largest_component_center_extent_m=(np.ptp(cells,axis=0)*FINE).tolist(),old_route_audit=reports,
                  rejected=rejected,mesh=audit_mesh(np.load(archive/'collision.npz'),plane),raw_sources={
                  str(p.relative_to(WORK)):digest(p) for p in [usd,occ,archive/'collision.npz',hist/'recording/rays.npz',
                  archive/'floor_collision.ply',archive/'obstacle_collision.ply',hist/'path_tests/routes.json']})
    save(out/'planning_receipt.json',criteria)
    print(scene,criteria['revised_counts'],[(c['id'],c.get('planned_length_m')) for c in case],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scene',choices=['s20','tum']);ap.add_argument('output',type=Path)
    ap.add_argument('--near-floor-cache',type=Path)
    args=ap.parse_args();run(args.scene,args.output,args.near_floor_cache)
