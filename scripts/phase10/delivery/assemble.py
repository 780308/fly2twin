"""Package verified source artifacts without re-encoding or changing model coefficients."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

from scripts.phase10.training.inputs import REPO, RUN
from .ablations import make as make_ablations


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def assemble(config, dest):
    selected=json.loads(config.read_text())
    for folder in ('model','isaac','media','evidence','reproduce'):
        (dest/folder).mkdir(parents=True,exist_ok=True)
    source=Path(selected['export'])
    scene=json.loads((source/'scene.json').read_text())
    for key in ('cloud','cameras'):
        copy(source/scene[key],dest/'model'/scene[key])
    copy(source/scene['cloud'],dest/'model/training_seed_points.ply')
    copy(selected['surface_cloud'],dest/'model'/scene['cloud'])
    scene['bounds']['source']='training_seed_points.ply'
    scene['cloud_provenance']='This run: voxel-fused model expected depth and RGB from training cameras; see surface_cloud.json.'
    copy(Path(selected['surface_cloud']).with_suffix('.json'),dest/'model/surface_cloud.json')
    cloud=scene['preferred_model']['path']
    copy(source/cloud,dest/'model/best_full_gaussians.ply')
    scene['gaussians']=scene['preferred_model']['path']='best_full_gaussians.ply'
    scene.pop('web_assets',None)
    # A schema-v2 export can carry an auxiliary legacy preview; copy any declared local files.
    for p in source.iterdir():
        if p.is_file() and p.name not in (cloud,'scene.json',scene['cloud'],scene['cameras']) and p.name in json.dumps(scene):
            copy(p,dest/'model'/p.name)
    scene['checkpoint']=selected['checkpoint']
    scene['checkpoint_description']='External full optimizer checkpoint. Preview.splat uses DC only. The default viewer loads the full PLY.'
    dump(dest/'model/scene.json',scene)
    dump(dest/'model/camera_and_scale.json',dict(
        world='TUM mocap to fixed right-handed Z-up world; scale in measured metres',
        optical='OpenCV right/down/+z; c2w transforms camera to world; w2c inverse',
        native_rgb=[640,480],K_opencv=[[525,0,319.5],[0,525,239.5],[0,0,1]],
        gsplat='add 0.5 to zero-index principal point for raster pixel-centre convention',
        usd='camera +y up and -z forward; c2w_optical @ diag(1,-1,-1,1); row-vector USD stores transpose',
        depth='raw uint16 divided by 5000; reproject depth-timestamp optical rays to RGB-time using separate mocap c2w; nearest-z buffer',
        film_camera=json.loads((RUN/'film/formal/camera_plan.json').read_text())))
    stage=Path(selected['stage'])
    for p in stage.parent.iterdir():
        if p.is_file():
            copy(p,dest/'isaac'/p.name)
    for arm,entry in selected['paired_stages'].items():
        for p in Path(entry).parent.iterdir():
            if p.is_file():
                copy(p,dest/'isaac'/arm/p.name)
    for label,path in selected['media_files'].items():
        copy(path,dest/'media'/label)
    for name,src in selected['evidence_files'].items():
        copy(src,dest/'evidence'/name)
    for p in (REPO/'scripts/phase10/reproduce').glob('*'):
        if p.is_file():
            shutil.copy2(p,dest/'reproduce'/p.name)
    copy(config,dest/'evidence/selected_config.json')
    copy(RUN/'runtime/training_env.txt',dest/'reproduce/training_environment.txt')
    copy(RUN/'runtime/metrics_env.txt',dest/'reproduce/metrics_environment.txt')
    copy(RUN/'film/formal/camera_plan.json',dest/'evidence/film_cameras.json')
    copy(RUN/'film/formal/dev_plan.json',dest/'evidence/film_dev_cameras.json')
    copy(REPO/'study/phase10/protocol.json',dest/'evidence/protocol.json')
    for name in ('index.html','src','vendor'):
        target=dest/'viewer'/name
        src=REPO/'viewer'/name
        if src.is_dir():
            shutil.copytree(src,target,dirs_exist_ok=True)
        else:
            copy(src,target)
    html=(REPO/'scripts/phase10/delivery/index.html').read_text()
    (dest/'index.html').write_text(html.replace('/* SUMMARY */{}',json.dumps(
        dict(rows=selected['rows'],film=selected['film_caption'],outcome=selected['short_conclusion'],arms=make_ablations(selected['fixed_arms'],dest)),ensure_ascii=False)))
    take=Path(selected['take'])
    with (dest/'evidence/frame_manifest.csv').open('w') as stream:
        cols=['frame','tick','t_s','x_m','y_m','z_m','qx','qy','qz','qw','wheel_angle_rad','wheel_velocity_rad_s',
              'hydra_view_matrix','hydra_projection_matrix','source_png','sha256']
        w=csv.DictWriter(stream,fieldnames=cols,lineterminator='\n');w.writeheader()
        for line in (take/'native_frames.jsonl').open():
            f=json.loads(line);r=f['render']
            record={k:f[k] for k in cols[1:10]}
            record.update(frame=f['index'],source_png=str(take/r['file']),sha256=r['sha256'])
            for k in ('wheel_angle_rad','wheel_velocity_rad_s'):
                record[k]=json.dumps(f[k],separators=(',',':'))
            for k in ('hydra_view_matrix','hydra_projection_matrix'):
                record[k]=json.dumps(r[k],separators=(',',':'))
            w.writerow(record)


def manifest(dest, config):
    selected=json.loads(config.read_text())
    manifest=dest/'evidence/artifact_manifest.json'
    entries=[]
    for path in sorted(dest.rglob('*')):
        if path.is_file() and path!=manifest:
            entries.append(dict(path=path.relative_to(dest).as_posix(),size=path.stat().st_size,sha256=sha(path)))
    external=[]
    for p in selected['external_artifacts']:
        path=Path(p).resolve()
        external.append(dict(path=str(path),size=path.stat().st_size,sha256=sha(path)))
    dump(manifest,dict(files=entries,external_artifacts=external,
        raw_frames='evidence/frame_manifest.csv; each source PNG is identified by absolute path and SHA-256',
        source_baseline='32ac9c1d00e38e29b34181b1b08841bde21ad731',
        model_origin=selected['export'],stage_origin=selected['stage']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('delivery',type=Path)
    p.add_argument('--manifest-only',action='store_true')
    a=p.parse_args()
    if a.manifest_only:manifest(a.delivery,a.config)
    else:assemble(a.config,a.delivery)
