"""Read full binary PLY files and both composed USD stages without GPU."""
from pathlib import Path
import hashlib
import json
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

A=Path(__file__).resolve().parent
B=A.parent
W=B.parent
H=W/'phase9_20261211'
T2=H/'visual_t2_001/export'
T3=B/'t3_fit_001/export'
PN=B/'native_t3_package_001/package'
P0=B/'native_t0_package_002'


def hd(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def ply(p):
    dtype=[]; current=''; n=0
    with p.open('rb') as s:
        while True:
            line=s.readline()
            if not line: raise ValueError(p)
            tokens=line.decode().split()
            if tokens[:2]==['element','vertex']: current='vertex'; n=int(tokens[-1])
            elif tokens[:1]==['element']: current='other'
            if current=='vertex' and tokens[:1]==['property']:
                dtype.append((tokens[2],{'float':'<f4','double':'<f8','uchar':'u1','uint8':'u1'}[tokens[1]]))
            if tokens==['end_header']: offset=s.tell(); break
    rows=np.memmap(p,shape=(n,),dtype=np.dtype(dtype),mode='r',offset=offset)
    return rows,{'n':n,'properties':len(dtype),'SHA256':hd(p),'file_bytes':p.stat().st_size,'trailing_bytes':p.stat().st_size-(offset+n*rows.dtype.itemsize),'has_all_finite_positions':all(np.isfinite(rows[str(k)]).all() for k in 'xyz')}


def stage_physics(s):
    records={}
    for p in s.Traverse():
        schemas=p.GetAppliedSchemas()
        if not any(n.startswith(('Physics','Physx')) for n in schemas) and not (p.IsA(UsdPhysics.Scene) or p.IsA(UsdPhysics.Joint)): continue
        records[str(p.GetPath())]={'apis':schemas,'type':p.GetTypeName(),'matrix':np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p)).tolist(), 'physics_attributes':{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx'))},'physics_rels':{r.GetName():[str(t) for t in r.GetTargets()] for r in p.GetRelationships() if r.GetName().startswith(('physics:','physx'))}}
    return records


if __name__=='__main__':
    results={}
    for a in ['T2','T3']:
        p=Path(json.loads((B/f't3_eval_001_{a.lower()}/render_receipt.json').read_text())['asset']); scene=json.loads((p/'scene.json').read_text());
        m,s=ply(p/scene['preferred_model']['path']); init,si=ply(p/scene['cloud']); view,sv=ply(B/f't3_eval_001_viewer/{a}/visible_depth.ply'); vjs=json.loads((B/f't3_eval_001_viewer/{a}/visible_scene.json').read_text());
        assert scene['gaussian_count']==s['n'] and sum(k.startswith('f_rest_') for k in m.dtype.names)==45 and scene['world_from_normalized']=={'center':[0.,0.,0.],'meters_per_unit':1.}
        assert vjs['cloud']=='visible_depth.ply'
        results[a]={'model':s,'initial_cloud':si,'visible_depth_points':sv,'full_sh_degree':scene['preferred_model']['sh_degree']}
    s=Usd.Stage.Open(str(PN/'tum_gaussian_patrol.usda')); t=Usd.Stage.Open(str(P0/'tum_patrol.usda'))
    pos=lambda m,names:np.column_stack([m[k] for k in names]); p=s.GetPrimAtPath('/World/Visual/PhaseIXGaussian');
    get=lambda n:np.asarray(p.GetAttribute(n).Get());
    coordinates=pos(m,'xyz'); usd_pos=get('positions');
    rest=pos(m,[f'f_rest_{i}' for i in range(45)]).reshape(-1,3,15).transpose(0,2,1); dc=pos(m,[f'f_dc_{i}' for i in range(3)]);
    sc=pos(m,[f'scale_{i}' for i in range(3)]); rot=pos(m,[f'rot_{i}' for i in range(4)]); op=m['opacity'];
    sh=get('radiance:sphericalHarmonicsCoefficients').reshape(-1,16,3); usd_rot=get('orientations')[:, [3, 0, 1, 2]];  # USD NumPy arrays expose xyzw, PLY stores wxyz.
    src_norm=rot/np.linalg.norm(rot,axis=1)[:,None]; normed=usd_rot/np.linalg.norm(usd_rot,axis=1)[:,None];
    deltas={'positions_m':float(np.max(np.abs(coordinates-usd_pos))),'sh_dc':float(np.max(np.abs(sh[:,0]-dc))),'sh_rest':float(np.max(np.abs(sh[:,1:]-rest))),'linear_scales_m':float(np.max(np.abs(get('scales')-np.exp(sc)))),'linear_opacities':float(np.max(np.abs(get('opacities')-1/(1+np.exp(-op))))),'orientations_raw':float(np.max(np.abs(usd_rot-rot))),'orientations_sign_invariant_normalized':float(np.max(np.minimum(np.linalg.norm(normed-src_norm,axis=1),np.linalg.norm(normed+src_norm,axis=1))))}
    pnames=('dynamic_scene.usdc','measured_collision.usdc','burger_dynamics.usda','model.json','route.json','replay.json','costmap.npz','robot_visual.usdc');
    results['usd']={'stage_Z_up':UsdGeom.GetStageUpAxis(s),'stage_metres_per_unit':UsdGeom.GetStageMetersPerUnit(s),'native_prim_type':p.GetTypeName(),'gaussian_count':len(usd_pos),'sh_degree':int(get('radiance:sphericalHarmonicsDegree')),'coefficients_per_splat_per_channel':sh.shape[1],'source_ply_hash_matches':p.GetAttribute('fly2twin:sourcePlySha256').Get()==results['T3']['model']['SHA256'],'gaussian_world_transform':np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p)).tolist(),'readback_max_difference':deltas,'count_physics_prims':len(stage_physics(s)),'full_composed_physics_identical':stage_physics(s)==stage_physics(t),'byte_identical_files':[name for name in pnames if hd(P0/name)==hd(PN/name)],'survey_visibility_in_t3':str(UsdGeom.Imageable(s.GetPrimAtPath('/World/RealRoom/Surface')).ComputeVisibility())}
    (A/'assets_independent.json').write_text(json.dumps(results,indent=2)+'\n')
