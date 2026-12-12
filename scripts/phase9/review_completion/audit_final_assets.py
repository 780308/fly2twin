"""Open final USD after relocation and read complete lidar grids and mesh."""
from collections import Counter
import json
import os
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from pxr import Usd, UsdGeom, UsdUtils
from audit_assets import A,B,H,hd,stage_physics

pack=B/'completion_delivery_003'
a=pack/'assets'; u=a/'tum_usd'; t3=u/'tum_gaussian_patrol.usda'; other=u/'tum_patrol.usda'
spz=a/'T3_full_sh3.spz'; histout=H/'outdoor_map_002'; loc=A/'relocated_delivery_003_tum_usd'
loc.mkdir(exist_ok=True)
for p in u.iterdir():
    to=loc/p.name
    if not to.exists(): os.link(p,to)
    assert hd(to)==hd(p)
review={}
for f in (t3,other):
    n=loc/f.name
    layers, assets, unresolved=UsdUtils.ComputeAllDependencies(str(n))
    assert not unresolved and not assets and all(Path(l.realPath).parent==loc for l in layers)
    assert all(not Path(s).is_absolute() for l in layers for s in l.GetExternalReferences())
    stage=Usd.Stage.Open(str(n)); assert stage and stage.GetDefaultPrim().GetName()=='World'
    review[f.name]={'all_dependencies_local':True,'resolved_relative_layers':{Path(l.realPath).name:list(l.GetExternalReferences()) for l in layers},'default_prim':str(stage.GetDefaultPrim().GetPath()),'axis':UsdGeom.GetStageUpAxis(stage),'metres_per_unit':UsdGeom.GetStageMetersPerUnit(stage)}
    if f==t3:
        prim=stage.GetPrimAtPath('/World/Visual/PhaseIXGaussian'); asserts=['positions','orientations','scales','opacities','radiance:sphericalHarmonicsCoefficients'];
        loaded={name:len(prim.GetAttribute(name).Get()) for name in asserts}; assert loaded['positions']==977383 and loaded[asserts[-1]]==977383*16
        review[f.name].update({'prim_type':prim.GetTypeName(),'payload_arrays':loaded,'sh':prim.GetAttribute('radiance:sphericalHarmonicsDegree').Get(),'source_PLY_sha256':prim.GetAttribute('fly2twin:sourcePlySha256').Get(),'all_20_physics_prims_match_T0':stage_physics(stage)==stage_physics(Usd.Stage.Open(str(loc/other.name)))})

for file in ['trajectory_tum_patrol.csv','contacts_tum_patrol.csv','physics_validation.json']:
    assert hd(a/'physx'/file)==hd(B/'native_t3_physx_001'/file)
assert hd(spz)==hd(B/'t3_spz_001/T3_full_sh3.spz')
for file in ['occupancy_map.npz','traversability_map.npz','collision_mesh.ply']:
    assert hd(a/'outdoor_lidar'/file)==hd(histout/file)
oc=np.load(a/'outdoor_lidar/occupancy_map.npz'); tr=np.load(a/'outdoor_lidar/traversability_map.npz'); state=oc['state']; classes=np.bincount(state.ravel(),minlength=3); states2d=np.bincount(tr['state'].ravel(),minlength=3)
labels,n=label(tr['center_candidate']); components=np.bincount(labels.ravel(),minlength=n+1)[1:]; candidate=tr['center_candidate']; resolution=float(oc['resolution']); ori=oc['origin']; rot=oc['R_gravity_from_lio'];
assert np.array_equal(ori,tr['origin']) and resolution==float(tr['resolution']); assert round(np.linalg.det(rot),10)==1.;
p=a/'outdoor_lidar/collision_mesh.ply'
with p.open('rb') as f:
    sizes={}
    while True:
        line=f.readline().split()
        if not line: raise ValueError('Incomplete PLY')
        if line[0]==b'element': sizes[line[1]]=int(line[2])
        if line[0]==b'end_header': break
    xyz=np.fromfile(f,dtype='<f4',count=sizes[b'vertex']*3).reshape(-1,3);
    face=np.fromfile(f,dtype=np.dtype([('n','u1'),('i','<i4',(3,))]),count=sizes[b'face']); assert not f.read(1);
    assert (face['n']==3).all() and face['i'].min()>=0 and face['i'].max()<len(xyz) and np.isfinite(xyz).all()
    tri=xyz[face['i']]; ar=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2; assert np.all(ar>0)
info={'relative_USD':review,'outdoor_LiDAR_maps_in_local_gravity_frame':{'shape_xyz':list(state.shape),'occupancy_counts_unknown_free_hit':classes.tolist(),'2d_counts_unknown_free_hit':states2d.tolist(),'resolution_m':resolution,'origin_m':ori.tolist(),'R_det':float(np.linalg.det(rot)),'R_orthonormality_max_abs_err':float(np.abs(rot.T@rot-np.eye(3)).max()),'supported_floor_cells':int(tr['floor_evidence'].sum()),'navigation_candidate_centres':int(candidate.sum()),'four_neighbour_components':int(n),'largest_4neighbour_component':int(components.max()),'mesh_vertices':len(xyz),'mesh_faces':len(face),'mesh_bbox_m':[xyz.min(0).tolist(),xyz.max(0).tolist()],'mesh_min_max_triangle_area_m2':[float(ar.min()),float(ar.max())],'asset_hashes':{f.name:hd(f) for f in (a/'outdoor_lidar').iterdir() if f.is_file()}},'SPZ_hash':hd(spz),'T3_PhysX_logs_match_source':'native_t3_physx_001'}
(A/'delivery_003_assets_independent.json').write_text(json.dumps(info,indent=2)+'\n'); print(json.dumps(info,indent=2))
