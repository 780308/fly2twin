"""Reconstruct the first feasible 16040 routes from geometry, camera and body clearances only."""
from itertools import product

import numpy as np
from scipy.spatial import cKDTree
from scripts.phase15.room_sensor import Room
from .common import CAP, K, LIST, NEW, PREP, W, errors, publish, read, rgb, rows, sha, z


def support(room):
    lower = np.floor(room.vertices[:,:2].min(axis=0)/.10)*.10
    upper = np.ceil(room.vertices[:,:2].max(axis=0)/.10)*.10
    nx, ny = np.rint((upper-lower)/.10).astype(int)
    yy,xx = np.mgrid[:ny,:nx]
    grid = lower + (np.stack((xx,yy),axis=-1)+.5)*.10
    coords = grid.reshape(-1,2)
    def rays(height, sign):
        points = np.c_[coords,np.full(len(coords),height)]
        directions = np.zeros_like(points)
        directions[:,2] = sign
        return room.rays(points,directions)['t_hit']
    floor = 1.48-rays(1.48,-1)
    ceiling = .08+rays(.08,1)
    gap = room.clearance(np.c_[coords,np.full(len(coords),.34)])
    good = (abs(floor)<=.04) & (ceiling>=1.48) & (ceiling<7.2) & (gap>=.18)
    return lower, cKDTree(coords[~good])


def main():
    room = Room(PREP/'source/skokloster-castle.glb',color=False)
    lower, unsafe = support(room)
    old = rows(LIST/'confirm_low.json')
    gallery = rows(LIST/'gallery_low.json')
    new = rows(NEW/'poses.json')
    meta = read(NEW/'geometry.json')
    lim = meta['limits']
    rng = np.random.Generator(np.random.PCG64(16040))
    min_near = []
    route = []
    for j, rebuilt in enumerate(meta['selected']):
        q0 = [v for _,v in sorted(old.items()) if v['segment']==f'confirm{j}']
        anchors = [v for v in gallery.values() if int(v['segment'][6:])//3==j]
        a,b = [np.array(v['base_xy_m']) for v in (q0[0],q0[-1])]
        heading = (b-a)/np.linalg.norm(b-a)
        normal = np.array([-heading[1],heading[0]])
        mid = (a+b)/2
        if normal@(np.mean([v['base_xy_m'] for v in anchors],axis=0)-mid)<0:
            normal = -normal
        options=[]
        for headings,length,offset in product(lim['yaw_delta_deg'],lim['length_m'],lim['lateral_m']):
            combinations=list(product(lim['longitudinal_m'],headings))
            options += [(length,offset,*combinations[i]) for i in rng.permutation(len(combinations))]
        l,lat,lon,angle=options[0]
        assert angle == 0 and len(q0)==10 and len(anchors)==24
        center = mid + normal*lat + heading*lon
        ends = center + np.array([-.5,.5])[:,None]*l*heading
        qs = [v for _,v in sorted(new.items()) if v['segment']==f'new{j}']
        xyz=np.stack([np.asarray(f['c2w'])[:3,3] for f in qs])
        assert np.allclose(np.linspace(*ends,10),[f['base_xy_m'] for f in qs],rtol=0,atol=1e-10)
        assert all(f['yaw_deg']==q0[0]['yaw_deg'] for f in qs)
        assert np.min(np.linalg.norm(np.diff(xyz,axis=0),axis=1))>=.06
        sweep=np.linspace(*ends,121)
        grid=lower+(np.floor((sweep-lower)/.10)+.5)*.10
        gap = unsafe.query(grid)[0].min()
        assert gap >= .134+.12071067811865475 + np.sqrt(.5)*.10
        assert np.isclose(gap,rebuilt['min_body_grid_clearance_m'],rtol=0,atol=1e-6)
        lens=room.clearance(xyz)
        assert lens.min() >= .05*np.sqrt(1+(320/420)**2+(240/420)**2)
        assert np.isclose(lens.min(),rebuilt['min_clearance_m'],rtol=0,atol=1e-6)
        for f in qs:
            nearest = min(((*errors(f['c2w'],g['c2w']),gid) for gid,g in gallery.items()))
            min_near.append([*nearest,f['id']])
        route.append(dict(segment=j,first_ordinal=0,sweep_cells=len(np.unique(grid,axis=0)),
                          support_gap_min_m=float(gap),lens_clearance_min_m=float(lens.min())))
    assert all(v['ordinal']==0 for v in meta['candidates_visited']) and len(meta['candidates_visited'])==4
    # Probe the archived reference sensor at fixed OLD gallery poses only.
    model=Room(PREP/'source/skokloster-castle.glb',color=True)
    v=[]
    for k in sorted(gallery)[::24]:
        img,depth=model.render(K,np.array(gallery[k]['c2w']))
        assert np.array_equal(depth,z(W,k)) and np.array_equal(img,rgb(W,k))
        v.append(k)
    build = CAP/'M90'
    all_frames=read(build/'manifest.json')
    assert all_frames['range_m']==[.5,6.] and all_frames['depth_scale']==5000
    for f in all_frames['frames']:
        for role in ('depth','rgb'):
            assert sha(build/f[role])==f['sha256'][role]
    publish('geometry',dict(routes=route,historical_W_fullframe_RGB_z_replayed=v,M90_build_files=724,
            closest_new_to_gallery=dict(zip(['distance_m','angle_deg','gallery','query'],min(min_near))),
            new_poses_within_5cm_of_gallery=sum(d<.05 for d, *_ in min_near)))


if __name__=='__main__':
    main()
