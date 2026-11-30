"""Integrate supported training camera-z into a static Truck surface and ray-test its exported OBJ."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import open3d as o3d

from recon.geometry.transforms import resize_K
from recon.io.common import dump,digest
from recon_core import fusion


def mesh_stats(mesh):
    v=np.asarray(mesh.vertices); f=np.asarray(mesh.triangles)
    edges=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    _,number,areas=mesh.cluster_connected_triangles()
    return dict(vertices=len(v),triangles=len(f),finite_vertices=bool(np.isfinite(v).all()),
            degenerate=int((np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)<1e-12).sum()),
            boundary_edges=int((counts==1).sum()),nonmanifold_edges=int((counts>2).sum()),
            components=len(number),largest_component_triangles=int(max(number)))


def build(run):
    started=time.perf_counter()
    out=run/'surface';out.mkdir(exist_ok=True)
    identity=json.loads((run/'train/identity.json').read_text())
    prep=Path(identity['prepared']); folder=Path(identity['fuse'])/'cache'
    m=json.loads((prep/'manifest.json').read_text()); split=json.loads((prep/'selection.json').read_text())
    train=np.array(split['train_indices']);dev=np.array(split['test_indices'])
    with np.load(prep/'cameras.npz') as z: ids=z['frame_ids'];K=z['K'];poses=z['c2w']
    with np.load(folder/'frames.npz') as z:lookup={int(f):i for i,f in enumerate(z['frame_ids'])}
    ix=np.array([lookup[int(f)] for f in ids[train]])
    z=np.load(folder/'depth_m.npy',mmap_mode='r')[ix]
    valid=np.load(folder/'good.npy',mmap_mode='r')[ix];H,W=z.shape[1:]
    K=resize_K(K,W,H,*m['resolution']);train_K=K[train];train_poses=poses[train]
    neigh=fusion.partners(train_poses)
    rows,cols=(v.ravel() for v in np.mgrid[:H,:W])
    voxel=.025;trunc=.10
    tsdf=o3d.pipelines.integration.ScalableTSDFVolume(voxel,trunc,o3d.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=2)
    stats=[]
    for local,i in enumerate(train):
        _,keep=fusion.supported_points(local,train_poses,train_K,z,valid,neigh,rows,cols)
        depth=np.where(keep.reshape(H,W),z[local],0).astype('f4')
        color=cv2.cvtColor(cv2.resize(cv2.imread(str(prep/m['frames'][i]['path'])),(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(color),o3d.geometry.Image(depth),depth_scale=1.,depth_trunc=4.,convert_rgb_to_intensity=False)
        k=K[i];intr=o3d.camera.PinholeCameraIntrinsic(W,H,k[0,0],k[1,1],k[0,2],k[1,2])
        tsdf.integrate(rgbd,intr,np.linalg.inv(poses[i]))
        stats.append(int(keep.sum()))
    mesh=tsdf.extract_triangle_mesh();raw=mesh_stats(mesh)
    if not o3d.io.write_triangle_mesh(str(out/'observed-raw.ply'),mesh): raise IOError(out)
    mesh.remove_degenerate_triangles().remove_duplicated_triangles().remove_duplicated_vertices().remove_unreferenced_vertices()
    labels,n,areas=mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.array(n)[np.asarray(labels)]<12);mesh.remove_unreferenced_vertices()
    if len(mesh.triangles)>120000:mesh=mesh.simplify_quadric_decimation(120000)
    mesh.remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices();mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(out/'collision.obj'),mesh,write_vertex_colors=False,write_triangle_uvs=False): raise IOError(out)
    if not o3d.io.write_triangle_mesh(str(out/'surface.ply'),mesh): raise IOError(out)
    loaded=o3d.io.read_triangle_mesh(str(out/'collision.obj'))
    summary=mesh_stats(loaded)
    if not summary['finite_vertices'] or summary['degenerate']:raise ValueError('Invalid reopened collision triangles')
    ray=o3d.t.geometry.RaycastingScene(nthreads=4)
    ray.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(loaded))
    projections=[];panels=[]
    for idx in list(train[::max(1,len(train)//8)])+list(dev):
        vv,uu=np.mgrid[:H:4,:W:4];k=K[idx];C=poses[idx]
        dir_cam=np.stack(((uu-k[0,2])/k[0,0],(vv-k[1,2])/k[1,1],np.ones_like(uu)),-1)
        rays=np.concatenate((np.broadcast_to(C[:3,3],dir_cam.shape),dir_cam@C[:3,:3].T),axis=2).astype('f4')
        zhat=ray.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        hit=np.isfinite(zhat)&(zhat>0)
        regions={'full':np.ones_like(hit), 'central_rectangle':(uu>.25*W)&(uu<.75*W)&(vv>.25*H)&(vv<.75*H),
                 'lower_strip':vv>=.75*H,'upper_strip':vv<.25*H}
        phase='train' if idx in train else 'dev'
        local=np.flatnonzero(train==idx)
        for key,area in regions.items():
            r=dict(frame_id=int(ids[idx]),split=phase,region=key,rays=int(area.sum()),hits=int((area&hit).sum()),
                   support_count=0,median_abs_z_work=None)
            if len(local):
                support=area&hit&valid[local[0],::4,::4]
                r['support_count']=int(support.sum())
                if support.any():r['median_abs_z_work']=float(np.median(np.abs(zhat[support]-z[local[0],::4,::4][support])))
            projections.append(r)
        if idx in dev[::max(1,len(dev)//4)]:
            ref=cv2.imread(str(prep/m['frames'][idx]['path']));ref=cv2.resize(ref,(uu.shape[1]*2,uu.shape[0]*2))
            depth=cv2.applyColorMap(np.uint8(np.where(hit,np.minimum(zhat,4)/4,0)*255),cv2.COLORMAP_TURBO);depth[~hit]=0
            panels.append(np.hstack((ref,cv2.resize(depth,(ref.shape[1],ref.shape[0]),interpolation=cv2.INTER_NEAREST))))
    cv2.imwrite(str(out/'raycast.jpg'),np.vstack(panels))
    with (out/'rays.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=projections[0]);writer.writeheader();writer.writerows(projections)
    totals={}
    for key in regions:
        rr=[r for r in projections if r['split']=='dev' and r['region']==key]
        n=sum(r['rays'] for r in rr);hits=sum(r['hits'] for r in rr);totals[key]=dict(rays=n,hits=hits,fraction=hits/n)
    dump(out/'asset.json',dict(units='arbitrary SfM work units',usage='static surface for ray queries and collision imports; unknown where unsupported',
         source_gaussian_scene='../export/scene.json',source_geometry='optical-z from training cameras after multiview support',
         train_views=len(train),dev_views=len(dev),voxel_work=voxel,truncation_work=trunc,depth_bounds_work=[.3,4.],
         support_pixel_count=sum(stats),min_component_faces=12,decimation_max_faces=120000,hole_filling=False,
         raw_mesh=raw,reloaded_collision=summary,model='collision.obj',colored_surface='surface.ply',raw_surface='observed-raw.ply',
         raycast_dev=totals,regions='image coordinates; central rectangle and strips, without semantic annotations',
         sha256=digest(out/'collision.obj'),elapsed_s=time.perf_counter()-started))
    print(json.dumps(dict(raw=raw,collision=summary,raycast_dev=totals)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);build(p.parse_args().run.resolve())
