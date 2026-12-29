"""Independent-room training data, metric visual-only USD and observation workers.

No ICL registration, collision mesh or controller is part of this room.
The original triangle scoring and rendering functions are used unmodified.
"""
import argparse
import csv
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np

from scripts.phase9.visual.input_data import Survey,backproject
from scripts.phase10.display import layout
from scripts.phase12.appearance import open_layout, read_rgb, write_rgb
from scripts.phase12.runtime import files,read,sha,write
from scripts.phase13.inputs import save_rows
from scripts.phase13.survey import dz
from scripts.phase14.construct import geometry
from .intake import K
from .room_geometry import SCENE

SCHEMA='fly2twin.phase15.train.v1'


class TrainSurvey(Survey):
    """Only the survey schema changes. Registered depth and RGB sampling stay inherited."""
    def __init__(self,path,config):
        self.path,self.config=path,config
        if config['schema']!=SCHEMA or config['scene']!=SCENE:
            raise ValueError('Expected a Phase XV room')
        for name,digest in config['frozen_survey_sha256'].items():
            if sha(path/name)!=digest:
                raise ValueError(name)
        meta=read(path/'survey.json')
        self.root=Path(meta['dataset_root'])
        if meta['metric_registration_gate']!='PASS' or meta['scene']!=SCENE:
            raise ValueError('Registration gate failed')
        with (path/'frames.csv').open() as f:
            self.rows=list(csv.DictReader(f))
        with np.load(path/'survey.npz') as s:
            for k in ('K','rgb_c2w','depth_c2w','train','holdout'):
                setattr(self,{'rgb_c2w':'rgb_poses','depth_c2w':'depth_poses'}.get(k,k),s[k])
        self.train_set,self.holdout_set=set(self.train),set(self.holdout)
        n=config['eligible_training_pairs']
        if (self.train.tolist()!=list(range(n)) or len(self.holdout) or len(self.rows)!=n
                or any(r['group']!='build' or int(r['frame_id'])!=i or r['training']!='True'
                       for i,r in enumerate(self.rows))):
            raise ValueError('Construction archive is not training only')
        np.testing.assert_array_equal(self.K,config['K'])
        np.testing.assert_array_equal(self.rgb_poses,self.depth_poses)
        assert self.rgb_poses.shape==(n,4,4) and np.isfinite(self.rgb_poses).all()
        r=self.rgb_poses[:,:3,:3]
        np.testing.assert_allclose(r@r.transpose(0,2,1),np.broadcast_to(np.eye(3),r.shape),atol=1.e-8)
        np.testing.assert_allclose(np.linalg.det(r),1.,atol=1.e-8)
        self.native_rays=backproject(config['width'],config['height'],self.K).astype('f4')


def make_layout(model,survey):
    # The historical run() constructs its own reader and has no factory parameter.
    # Bind the training-only adapter just in this single-use, single-job CPU process.
    old=layout.Survey
    start=perf_counter()
    dest=model/'layout'
    protocol=survey.path/'protocol.json'
    try:
        layout.Survey=TrainSurvey
        layout.run(survey.path,protocol,dest,raw=survey.root)
    finally:
        layout.Survey=old
    doc=read(dest/'layout.json')
    doc.update(atlas_sha256=sha(dest/'rgb.png'),raw_dataset=str(survey.root),
               survey_sha256=sha(survey.path/'survey.npz'),survey_protocol_sha256=sha(protocol),
               seconds=perf_counter()-start)
    write(dest/'layout.json',doc)
    return open_layout(model,survey)


def fuse(raw,out,*,scene=SCENE,budget=362,width=640,height=480):
    start=perf_counter()
    pack=read(raw/'manifest.json')
    rows=pack['frames']
    if (pack['scene']!=scene or len(rows)!=budget or len({r['site'] for r in rows})!=budget or
            (pack['width'],pack['height'])!=(width,height) or (width,height)!=(640,480)
            or pack['K']!=K or pack['depth_scale']!=5000 or pack['range_m']!=[.5,6.]):
        raise ValueError('Acquisition camera, scene, budget or units changed')
    times=np.asarray([r['timestamp_s'] for r in rows])
    poses=np.asarray([r['c2w'] for r in rows],float)
    np.testing.assert_array_equal(poses[:,2,3],[r['height_m'] for r in rows])
    assert (np.diff(times)>0).all() and np.isfinite(poses).all()
    deps,train,contribution={},{},[]
    for i,r in enumerate(rows):
        t=r['timestamp_s']
        train[i]=dict(frame_id=i,raw_index=i,depth_index=i,rgb=r['rgb'],depth=r['depth'],rgb_s=t,depth_s=t,
                      pose_gap_s=0.,group='build',training=True)
        for m in ('rgb','depth'):
            assert r[m]==f"{m}/{r['id']}.png"
            deps[r[m]]=r['sha256'][m]
        d=dz(raw,r)
        assert (d.shape==(height,width) and ((d==0)|((d>=2500)&(d<=30000))).all())
        eff=(d>=2500)&(d<30000)
        contribution.append(dict(id=r['id'],frame=i,height_m=r['height_m'],valid=int((d>0).sum()),
                                 integrated=int(eff.sum()),under_1m=int((eff&(d<5000)).sum())))
    if files(raw)!={**deps,'manifest.json':sha(raw/'manifest.json')} or len(deps)!=2*budget:
        raise ValueError('Unexpected files or bytes in training archive')
    ts=out/'survey'
    ts.mkdir()
    train=list(train.values())
    save_rows(ts/'frames.csv',train)
    save_rows(ts/'contributions.csv',contribution)
    intr=np.asarray(K,float)
    np.savez(ts/'survey.npz',K=intr,rgb_c2w=poses,depth_c2w=poses,train=np.arange(budget),holdout=np.array([],int))
    np.savez(ts/'mapping.npz',c2w=poses,raw_ids=np.arange(budget),names=[r['depth'] for r in rows],
             gaps=np.zeros(budget),timestamps=times)
    (ts/'raw_inputs.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in deps.items()))
    t1=perf_counter()
    surface=geometry(raw,ts,train,poses,intr)
    print(surface,flush=True)
    write(ts/'survey.json',dict(scene=scene,dataset_root=str(raw),units='m',depth='optical z /5000',
          floor='calibrated world Z=0',training_surface=surface,metric_registration_gate=surface['gate'],
          train_frames=budget,holdout_frames=0))
    if surface['gate']!='PASS':
        raise RuntimeError('Training registration failed')
    protocol=dict(schema=SCHEMA,scene=scene,K=K,width=width,height=height,frozen_survey_sha256=files(ts),
                  depth_range_m=[.5,6.],depth_png_units_per_m=5000,input_manifest_sha256=sha(raw/'manifest.json'),
                  eligible_training_pairs=budget,camera_convention='metric Z up, OpenCV right down forward, optical z')
    write(ts/'protocol.json',protocol)
    t2=perf_counter()
    roster=make_layout(out,TrainSurvey(ts,protocol))
    sources=[dict(r,**{k:contribution[r['frame']][k] for k in ('id','height_m')}) for r in roster['selected']]
    save_rows(out/'sources.csv',sources)
    write(out/'audit.json',dict(scene=scene,group=pack['group'],seconds=dict(inspect=t1-start,fuse=t2-t1,
          layout=perf_counter()-t2),input_sha256=sha(raw/'manifest.json'),geometry=surface,
          total_m2=roster['total_area_m2'],observed_m2=roster['observed_area_m2'],assigned_m2=roster['assigned_area_m2'],
          atlas_slots=len(sources),low_slots=sum(r['height_m']==.18 for r in sources),
          low_area_m2=sum(r['assigned_area_m2'] for r in sources if r['height_m']==.18),
          effective_frames=sum(r['integrated']>0 for r in contribution),input_frames=budget,
          valid_pixels=sum(r['valid'] for r in contribution),effective_pixels=sum(r['integrated'] for r in contribution)))


def package(model,out):
    from scripts.phase8.scene.build_room import open_tsdf,write_surface
    from scripts.phase10.display.package import build
    base=out/'base'
    base.mkdir()
    mesh=model/'survey/registered_rgbd_tsdf.ply'
    write_surface(base/'survey_visual.usdc',*open_tsdf(mesh))
    # Legacy package writer accepts this layer name. Only a metric visual sublayer is composed.
    (base/'tum_patrol.usda').write_text('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n'
                                        '    upAxis = "Z"\n    subLayers = [@./survey_visual.usdc@]\n)\n')
    write(base/'package_receipt.json',dict(scene=SCENE,stage='scene.usda',sha256=files(base),
          survey_surface_sha256=sha(mesh),visual_only=True,group=read(model/'audit.json')['group']))
    build(base,model/'layout/layout.npz',model/'layout/rgb.png',out/'scene')
    shutil.rmtree(base)


def reopen(model,raw,package,out):
    from scripts.phase8.scene.build_room import open_tsdf
    from scripts.phase10.audit.reopen_assets import usd_stage
    from scripts.phase12.appearance_package import check_shader
    from scripts.phase13.mesh import Mesh
    start=perf_counter()
    train=TrainSurvey(model/'survey',read(model/'survey/protocol.json'))
    assert train.root==raw and sha(raw/'manifest.json')==train.config['input_manifest_sha256']
    receipt=read(package/'package_receipt.json')
    assert receipt['scene']==SCENE and receipt['visual_only']
    for name,digest in receipt['sha256'].items():
        assert sha(package/name)==digest
    roster=open_layout(model,train)
    path=package/'scene.usda'
    stage,surf,xyz,faces,tex,deps=usd_stage(path)
    assert set(deps)=={'scene.usda','survey_visual.usdc','appearance.png'}
    shader=check_shader(stage,surf,tex)
    mesh=model/'survey/registered_rgbd_tsdf.ply'
    x,_,_,f=open_tsdf(mesh)
    np.testing.assert_array_equal(x,xyz)
    np.testing.assert_array_equal(f,faces)
    assert sha(mesh)==receipt['survey_surface_sha256']==roster['mesh_sha256']
    assert tex['sha256']==roster['atlas_sha256'] and receipt['layout_sha256']==roster['layout_sha256']
    with np.load(model/'layout/layout.npz') as uv:
        np.testing.assert_array_equal(uv['faces'],f)
        np.testing.assert_array_equal(uv['uv'].reshape(-1,2),tex['uv'])
        np.testing.assert_array_equal(uv['selected'],[r['frame'] for r in roster['selected']])
    atlas=read_rgb(package/'appearance.png',4096,4096)
    for row in roster['selected']:
        l,t,w,h=layout.tile(row['slot'])
        photo=train.rgb(row['frame'],w,h)
        np.testing.assert_array_equal(cv2.copyMakeBorder(photo,2,2,2,2,cv2.BORDER_REPLICATE),
                                      atlas[t-2:t+h+2,l-2:l+w+2])
    t1=perf_counter()
    sensor=Mesh(path)
    t2=perf_counter()
    rgb,z,_=sensor(train.rgb_poses[0],train.K,640,480)
    if rgb.shape!=(480,640,3) or not np.isfinite(z).all() or not (z>0).any():
        raise ValueError('First image readback failed')
    write(out/'reopen.json',dict(status='PASS',scene=SCENE,group=receipt['group'],model=sha(mesh),
          atlas=tex['sha256'],slots=len(roster['selected']),layout=roster['layout_sha256'],shader=shader,
          dependencies=deps,physical_prims=0,elapsed_s=perf_counter()-start,load_s=t2-t1,
          first_s=perf_counter()-t2,valid=int((z>0).sum())))


def observe(package,tag,out,requests):
    from scripts.phase13.mesh import Mesh
    from .room import validate_frames
    t0=perf_counter()
    sensor=Mesh(package/'scene.usda')
    receipt=read(package/'package_receipt.json')
    assert receipt['scene']==SCENE and all(v==receipt['sha256'][k] for k,v in sensor.deps.items())
    loaded=perf_counter()
    records=[]
    for label,path in requests:
        spec=read(Path(path))
        validate_frames(spec,spec['frames'])
        assert (spec['near_m'],spec['far_m'])==(.05,10.)
        d=out/label
        (d/'rgb').mkdir(parents=True)
        (d/'z').mkdir()
        rows=[]
        for frame in spec['frames']:
            key=frame['id']
            t=perf_counter()
            rgb,z,alpha=sensor(np.asarray(frame['c2w']),np.asarray(frame['K'],float),frame['width'],frame['height'])
            elapsed=perf_counter()-t
            assert np.isfinite(z).all() and rgb.shape==(spec['height'],spec['width'],3)
            a,b=d/'rgb'/(key+'.png'),d/'z'/(key+'.npy')
            write_rgb(a,rgb)
            np.save(b,z.astype('f4'),allow_pickle=False)
            valid=(z>0)&(alpha>=.6)
            rows.append(dict(id=key,status='PASS' if valid.any() else 'EMPTY',valid=int(valid.sum()),
                             elapsed_s=elapsed,rgb_sha256=sha(a),z_sha256=sha(b)))
        write(d/'manifest.json',dict(scene=SCENE,asset=tag,backend=sensor.backend,z_definition=sensor.depth_source,
              requests_sha256=sha(Path(path)),model=sensor.deps,frames=rows,total=len(rows),
              errors=0,empty=sum(r['status']=='EMPTY' for r in rows)))
        records.extend(rows)
    write(out/'stats.json',dict(tag=tag,load_s=loaded-t0,first_s=records[0]['elapsed_s'],
          render_s=sum(r['elapsed_s'] for r in records),wall_s=perf_counter()-t0,n=len(records),
          errors=0,empty=sum(r['status']=='EMPTY' for r in records)))


if __name__=='__main__':
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(required=True)
    for fn,keys in [(fuse,['raw','out']),(package,['model','out']),(reopen,['model','raw','package','out'])]:
        q=subs.add_parser(fn.__name__)
        for k in keys:
            q.add_argument(k,type=Path)
        q.set_defaults(fn=fn)
    q=subs.add_parser('observe')
    for k in ('package','out','tag'):
        q.add_argument('--'+k,type=str if k=='tag' else Path,required=True)
    q.add_argument('--requests',action='append',nargs=2,required=True)
    q.set_defaults(fn=observe)
    options=vars(p.parse_args())
    options.pop('fn')(**options)
