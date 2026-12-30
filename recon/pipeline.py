# SPDX-License-Identifier: Apache-2.0
"""Content-addressed, independently restartable offline stages."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .io.common import load_json, load_manifest, stage_manifest, dump, digest, image_loader
from .geometry.transforms import resize_K, normalization

STAGES = ('prepare','pose','depth','fuse','train','eval','export')


def file_inputs(cfg):
    """Enumerate legacy audit inputs. The runner uses the stage receipts instead."""
    if cfg.get('depth', {}).get('backend') == 'registered':
        raise ValueError('file_inputs/fingerprint audit legacy inputs only; use registered depth stage receipts for exact consumed files')
    if cfg.get('video'):
        paths = [Path(cfg['video'])]
    elif cfg.get('delivery'):
        from .io.delivery import files
        paths = files(cfg['delivery'])
    else:
        paths = [Path(cfg['manifest'])]
        manifest = load_manifest(cfg['manifest'])
        paths += [Path(row['path']) for row in manifest['frames']]
    for key in ('cameras','selection','normalization_file','body_poses'):
        if cfg.get(key): paths.append(Path(cfg[key]))
    depth = cfg.get('depth',{})
    if depth.get('cache'):
        folder = Path(depth['cache'])
        from .depth.cache import prediction_files
        paths.extend(prediction_files(folder))
    if depth.get('weights'): paths.append(Path(depth['weights']))
    pose = cfg.get('pose',{})
    if pose.get('xfeat_weights'): paths.append(Path(pose['xfeat_weights']))
    if cfg.get('eval',{}).get('omega_dir'):
        folder=Path(cfg['eval']['omega_dir'])
        paths += [folder/name for name in ('depth.npy','conf.npy','frame_ids.npy')]
    return sorted(set(paths))


def fingerprint(cfg):
    """Whole-config hash for legacy audits, not for stage cache or registered data."""
    h=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode())
    for path in file_inputs(cfg):
        h.update(str(path).encode()); h.update(digest(path).encode())
    # Cache also invalidates when installed numerical code changes.
    for path in sorted(Path(__file__).parent.rglob('*.py')):
        h.update(path.relative_to(Path(__file__).parent).as_posix().encode());h.update(digest(path).encode())
    import recon_core
    core = Path(recon_core.__file__).parent
    for path in sorted(core.rglob('*.py')):
        relative = path.relative_to(core)
        if relative.parts[0] == 'tests': continue
        h.update(('recon_core/' + relative.as_posix()).encode());h.update(digest(path).encode())
    return h.hexdigest()


def prepare(cfg, out):
    if cfg.get('video'):
        from .video.stages import prepare_video
        manifest=prepare_video(cfg,out)
    elif cfg.get('delivery'):
        from .io.delivery import load
        manifest,source=load(cfg['delivery'])
        dump(out/'delivery.json',dict(package=str(Path(cfg['delivery']).resolve()),pose_source=source,
                                      verified_hashes=manifest['delivery_verified_hashes'],frames=len(manifest['frames'])))
    else:
        manifest=load_manifest(cfg['manifest'])
        if 'schema_version' in manifest:
            from .input_contract import adapt_manifest
            manifest=adapt_manifest(manifest,cfg['manifest'],cfg)
    count_before_exclusion=len(manifest['frames'])
    if cfg.get('exclude_frames'):
        # Explicit, recorded removal (e.g. frames SfM cannot register); never silent.
        drop=set(int(i) for i in cfg['exclude_frames'])
        missing=drop-{int(r['frame_id']) for r in manifest['frames']}
        if missing: raise ValueError(f'exclude_frames not in manifest: {sorted(missing)}')
        manifest=dict(manifest,frames=[r for r in manifest['frames'] if int(r['frame_id']) not in drop])
        dump(out/'excluded_frames.json',dict(frame_ids=sorted(drop),remaining=len(manifest['frames'])))
    rows=manifest['frames']
    ids=np.asarray([r['frame_id'] for r in rows])
    if any(type(r['timestamp_ns']) is not int or not np.iinfo(np.int64).min <= r['timestamp_ns'] <= np.iinfo(np.int64).max for r in rows):
        raise ValueError('Each frame timestamp_ns must be an int64 nanosecond timestamp')
    times=np.asarray([r['timestamp_ns'] for r in rows],np.int64)
    if len(ids)<2 or len(set(ids.tolist()))!=len(ids) or np.any(ids[1:]<=ids[:-1]) or np.any(times[1:]<=times[:-1]):
        raise ValueError('Manifest needs unique increasing integer IDs and increasing timestamp_ns')
    if ids.dtype.kind not in 'iu': raise ValueError('Frame IDs must be integers')
    poses=None
    sparse={}
    if cfg.get('cameras'):
        with np.load(cfg['cameras'],allow_pickle=False) as z:
            missing={'frame_ids','c2w','K'}-set(z.files)
            if missing:
                raise ValueError(f'cameras NPZ missing required arrays {sorted(missing)}')
            if not np.array_equal(z['frame_ids'], ids):
                raise ValueError('cameras.frame_ids differ from the prepared manifest; supply matching IDs in order')
            poses=z['c2w'].copy()
            K=z['K'].copy()
            if 'timestamp_ns' in z and not np.array_equal(z['timestamp_ns'], times):
                raise ValueError('cameras.timestamp_ns differs from the manifest; check association and clock domains')
            sparse={key:z[key].copy() for key in ('points','colors') if key in z}
    else:
        if 'K' not in manifest and (cfg.get('body_poses') or all('c2w' in r for r in rows)):
            raise ValueError('Calibrated pose modes require manifest K')
        # Image-only COLMAP estimates its shared OPENCV camera; this placeholder is never used for rendering.
        K=np.broadcast_to(np.asarray(manifest.get('K',np.eye(3)),float),(len(ids),3,3)).copy()
        if cfg.get('body_poses'):
            from .geometry.transforms import interpolate, trajectory_samples
            with np.load(cfg['body_poses'],allow_pickle=False) as z:
                missing={'timestamp_ns','position','quaternion_xyzw'}-set(z.files)
                if missing:
                    raise ValueError(f'body_poses NPZ missing required arrays {sorted(missing)}')
                t,p,q=trajectory_samples(z['timestamp_ns'],z['position'],z['quaternion_xyzw'])
            if 'body_from_camera' not in cfg:
                raise ValueError('body_poses requires calibrated body_from_camera; supply the 4x4 T_BC transform')
            from .input_contract import canonical_pose
            extrinsic=canonical_pose(cfg['body_from_camera'],'c2w','m','body_from_camera')
            poses,valid=interpolate(times,t,p,q,extrinsic,cfg.get('time_offset_ms',0))
            if not valid.all():
                raise ValueError(f'Frames {ids[~valid].tolist()} fall outside the body trajectory after time_offset_ms; '
                                 'check clocks or explicitly exclude these frames')
        elif all('c2w' in r for r in rows):
            poses=np.array([r['c2w'] for r in rows],float)
    if poses is not None:
        from .input_contract import validate_K
        if K.shape != (len(ids), 3, 3):
            raise ValueError('Camera archive K needs one 3x3 matrix per frame')
        validate_K(K, 'external camera K')
        if (poses.shape!=(len(ids),4,4) or not np.isfinite(poses).all()
                or not np.allclose(poses[:,3],[0,0,0,1],atol=1e-7)):
            raise ValueError('Invalid homogeneous c2w')
        R=poses[:,:3,:3]
        if not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(R),1,atol=1e-5):
            raise ValueError('c2w rotations must be proper rotations')
    # Blur reference is the candidate sequence, before motion-keyframe thinning.
    from .keyframes.selection import blur_mask
    import cv2
    sharp=[]
    decoded_resolution=tuple(reversed(manifest.get('resolution', ())))
    calibrated_rgb = 'input_calibration' in manifest or bool(cfg.get('delivery'))
    rgb_flags = cv2.IMREAD_UNCHANGED if calibrated_rgb else cv2.IMREAD_GRAYSCALE
    for row in rows:
        im=cv2.imread(row['path'], rgb_flags)
        if im is None:
            raise ValueError(f'Frame {row["frame_id"]} cannot decode RGB path {row["path"]}; restore the image or explicitly exclude the frame')
        if calibrated_rgb:
            if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3:
                raise ValueError(f'Frame {row["frame_id"]} requires three-channel RGB8; convert explicitly before import')
            if im.shape[:2] != decoded_resolution:
                raise ValueError(f'Frame {row["frame_id"]}: decoded RGB resolution {im.shape[1::-1]} differs from manifest.resolution; correct resolution and K')
            if cfg.get('delivery'):
                # Preserve the original JPEG decoder's grayscale blur scores and split.
                im = cv2.imread(row['path'], cv2.IMREAD_GRAYSCALE)
                if im is None:
                    raise ValueError(f'Frame {row["frame_id"]} cannot decode delivery grayscale; restore the image')
            else:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        sharp.append(cv2.Laplacian(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA),cv2.CV_64F).var())
    blur,_=blur_mask(sharp)
    if cfg.get('keyframes',{}).get('enabled',False):
        if poses is None: raise ValueError('Motion keyframes require poses')
        from .keyframes.selection import select
        options={k:v for k,v in cfg['keyframes'].items() if k!='enabled'}
        chosen=select(times,poses,**options)
        ids,times,poses,K=ids[chosen],times[chosen],poses[chosen],K[chosen]
        rows=[rows[i] for i in chosen]
        blur=blur[chosen]
    if cfg.get('selection'):
        selection=load_json(cfg['selection'])
        from .input_contract import validate_split
        validate_split(selection, ids)
        # Frozen splits are authoritative; never recalculate historical blur selection.
    else:
        mode=cfg.get('split',{}).get('mode','holdout')
        if mode not in ('holdout','all_clear'): raise ValueError('Unknown split mode')
        test=np.arange(7,len(ids),8) if mode=='holdout' else np.array([],dtype=int)
        candidates=np.flatnonzero(~blur) if cfg.get('split',{}).get('exclude_blur',True) else np.arange(len(ids))
        train=np.setdiff1d(candidates,test)
        selection=dict(train_indices=train.tolist(),test_indices=test.tolist(),train_frame_ids=ids[train].tolist(),
                       test_frame_ids=ids[test].tolist(),interpolation_frame_ids=ids[test].tolist(),holdout_frame_ids=[])
    if not selection['train_indices']:
        raise ValueError('No training frames remain; review the split, exclusions or blur diagnostics')
    if set(selection['train_indices'])&set(selection['test_indices']): raise ValueError('Train/test overlap')
    subsets={k:selection[k+'_frame_ids'] for k in ('holdout','interpolation') if k+'_frame_ids' in selection}
    if subsets and set().union(*map(set,subsets.values()))!=set(ids[selection['test_indices']]):
        raise ValueError('Test subset IDs disagree with frozen test indices')
    if not subsets: subsets={'test':ids[selection['test_indices']].tolist()}
    dump(out/'manifest.json',dict(manifest,frames=rows))
    dump(out/'selection.json',selection)
    dump(out/'subsets.json',subsets)
    dump(out/'intake.json', dict(candidates=count_before_exclusion, selected=len(rows),
        train=len(selection['train_indices']), test=len(selection['test_indices']),
        blur_frame_ids=ids[blur].tolist(), explicitly_excluded=cfg.get('exclude_frames', []),
        input_schema=manifest.get('schema_version','legacy')))
    arrays=dict(frame_ids=ids,timestamp_ns=times,K=K,blur=blur,**sparse)
    if poses is not None: arrays['c2w']=poses
    np.savez(out/'inputs.npz',**arrays)


def pose(cfg, out, root):
    from .poses.pipeline import estimate
    with np.load(root/'prepare/inputs.npz',allow_pickle=False) as z: data=dict(z)
    manifest=load_json(root/'prepare/manifest.json')
    settings=cfg.get('pose',{})
    provider=settings.get('provider','external' if 'c2w' in data else 'colmap')
    refine=settings.get('refine','none')
    if provider=='external':
        if 'c2w' not in data:
            raise ValueError('pose.provider external requires camera matrices; supply embedded c2w, cameras or a body trajectory')
        declared=manifest.get('input_calibration', {})
        units=declared.get('pose_units', settings.get('units', 'arbitrary'))
        scale_source=declared.get('source', {}).get('scale_source', settings.get('scale_source'))
        if cfg.get('delivery') and settings.get('units') != 'arbitrary':
            units='meters'
            scale_source=load_json(root/'prepare/delivery.json')['pose_source']
        report=dict(provider=provider,registered=len(data['frame_ids']),input_frames=len(data['frame_ids']),
                    units=units,recomputed=False,scale_source=scale_source,
                    scale_status=('known' if units=='meters' and scale_source else
                                  'declared_without_source' if units=='meters' else 'relative'))
    elif provider=='glomap':
        from .video.stages import glomap
        data,report=glomap(data,manifest,out,cfg.get('sfm',{}))
    else:
        estimate(data,manifest,out,settings,provider)
        with np.load(out/'cameras.npz',allow_pickle=False) as z: data=dict(z)
        report=load_json(out/'report.json')
    height=settings.get('metric',{}).get('camera_height_m')
    if report['units']=='arbitrary' and height is not None:
        from .poses.metric import camera_height_scale
        if 'points' not in data:
            raise ValueError('Camera-height scaling requires sparse 3D points; supply a supported SfM or camera archive with points')
        scale,diagnostic=camera_height_scale(data['c2w'],data['points'],height)
        data['c2w'][:,:3,3]*=scale
        data['points']*=scale
        report.update(units='meters',scale_assumption=diagnostic,scale_status='assumed')
    if refine=='ba':
        refinement=out/'refine'
        refinement.mkdir()
        if (out/'manifest.json').exists(): manifest=load_json(out/'manifest.json')
        estimate(data,manifest,refinement,dict(settings,units=report['units']),'external')
        with np.load(refinement/'cameras.npz',allow_pickle=False) as z: data=dict(z)
        report['refinement']=load_json(refinement/'report.json')
    report.update(provider=provider,refine=refine)
    np.savez(out/'cameras.npz',**data)
    dump(out/'report.json',report)


def depth(cfg, out, root):
    settings = cfg.get('depth', {})
    if settings.get('backend') == 'registered':
        from .depth.registered import build
        build(settings, out, load_world_data(root))
        dump(out/'source.json', dict(folder='.', backend='registered', reused_predictions=False))
        return
    manifest = stage_manifest(root)
    reused = bool(settings.get('cache'))
    folder = Path(settings['cache']).resolve() if reused else out
    if not reused:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable for Omega inference; use a CUDA environment, an explicit depth.cache, or registered depth')
        from .depth.backends import infer_windows
        infer_windows(manifest, settings, out)
    from .depth.cache import iter_windows
    ids = np.asarray([r['frame_id'] for r in manifest['frames']])
    width, height = settings.get('resolution', [512, 288])
    windows = sum(1 for _ in iter_windows(folder, ids, width, height))
    dump(out/'source.json', dict(folder=str(folder) if reused else '.', reused_predictions=reused,
                                 backend='omega_windows', frames=len(ids), windows=windows))


def depth_folder(root):
    """Resolve generated predictions inside this verified attempt, including copied runs."""
    source = load_json(root/'depth/source.json')
    if source.get('reused_predictions') is False:
        return (root/'depth').resolve()
    return Path(source['folder'])


def fused_depth_inputs(cfg, out, root, data):
    from .depth.cache import load_windows
    from recon_core.scale import batch_window_scales
    from .fusion.cloud import cache_depths
    ids, train = data['frame_ids'], data['train_indices']
    folder = depth_folder(root)
    sw, sh = data['manifest']['resolution']
    settings = cfg.get('depth', {})
    if settings.get('backend') == 'registered':
        import os
        cache = out/'cache'
        cache.mkdir()
        for name in ('depth_m.npy', 'good.npy', 'frames.npz'):
            (cache/name).symlink_to(os.path.relpath(folder/name, cache))
        depths, good = (np.load(cache/name, mmap_mode='r', allow_pickle=False) for name in ('depth_m.npy','good.npy'))
        width, height = depths.shape[:0:-1]
        return depths, good, np.ones(len(ids)), np.empty(0), [], [], [], (width, height)
    width, height = settings.get('resolution', [512, 288])
    train_ids = ids[train]
    retained = []
    for win in load_windows(folder, ids, width, height):
        keep = np.isin(win['idx'], train_ids)
        if keep.any():
            retained.append(dict(id=win['id'], idx=win['idx'][keep], new=np.intersect1d(win['new'],train_ids),
                                 **{k:win[k][keep] for k in ('vc','vR','depth','conf')}))
    scales,trajectory,edges=batch_window_scales(retained,ids,data['c2w_m'])
    depths,good,frame_scales=cache_depths(retained,scales,ids,out/'cache',width,height)
    return depths, good, frame_scales, scales, trajectory, edges, retained, (width, height)


def fuse(cfg,out,root):
    from recon_core.fusion import colored_cloud
    data=load_world_data(root)
    ids,poses,K=data['frame_ids'],data['c2w_m'],data['K_native']
    train=data['train_indices'];train_ids=ids[train]
    depths,good,frame_scales,scales,trajectory,edges,retained,(width,height)=fused_depth_inputs(cfg,out,root,data)
    paths={str(r['frame_id']):r['path'] for r in data['manifest']['frames']}
    sw,sh=data['manifest']['resolution']
    cap=int(cfg.get('fusion',{}).get('max_points',300000))
    if not 4<=cap<=1000000: raise ValueError('Initialization cap must be 4..1000000')
    Kd,depth_train,good_train=resize_K(K[train],width,height,sw,sh),depths[train],good[train]
    extra,revisit={},None
    if cfg.get('fusion',{}).get('revisit',False):
        # Surfaces seen again by other windows: one more scale factor per frame (recon_core.revisit); the cache keeps the corrected depth.
        from recon_core.revisit import frame_log_scale_corrections
        owner=np.full(len(ids),-1)
        for k,win in enumerate(retained): owner[np.searchsorted(ids,win['new'])]=k
        corrections,revisit=frame_log_scale_corrections(poses[train],Kd,depth_train,good_train,owner[train])
        factor=np.exp(corrections)
        depth_train*=factor[:,None,None].astype(np.float32)
        for row,d,f in zip(train,depth_train,factor): depths[row]=d;frame_scales[row]*=f
        depths.flush();extra=dict(revisit_log_scale=corrections)
    ignore_missing=cfg.get('fusion',{}).get('ignore_missing_support',False)
    xyz,rgb,info=colored_cloud(train_ids,poses[train],Kd,depth_train,good_train,paths,max_points=cap,
                               ignore_missing_support=ignore_missing,
                               ignore_orientation='input_calibration' in data['manifest'])
    available=np.any(good_train,axis=(1,2))
    if len(xyz)<4:
        raise ValueError(f'Insufficient fused points ({len(xyz)} from {available.sum()}/{len(train)} usable training frames); '
                         'check pose scale, depth units, masks and overlapping views')
    np.savez(out/'initial.npz',points=xyz.astype(np.float32),colors=rgb.astype(np.float32))
    np.savez(out/'scales.npz',frame_ids=train_ids,scales=frame_scales[train],window_scales=scales,**extra)
    dump(out/'report.json',dict(frame_count=len(train),depth_slots=len(ids),populated_slots=int(np.any(good,axis=(1,2)).sum()),
         points_at_2cm=info['points_2cm'],points=info['points'],voxel_m=info['voxel_m'],window_scales=scales.tolist(),trajectory=trajectory,edges=edges,
         units='scene_units' if data['arbitrary_scale'] else 'meters', voxel_size=info['voxel_m'],
         voxel_units='scene_units' if data['arbitrary_scale'] else 'meters',
         empty_training_frame_ids=train_ids[~available].tolist(), good_pixels=int(good_train.sum()),
         training_pixels=int(good_train.size), ignore_missing_support=ignore_missing,
         **({} if revisit is None else dict(revisit=revisit))))


def load_world_data(root):
    with np.load(root/'pose/cameras.npz',allow_pickle=False) as z: data=dict(z)
    manifest=stage_manifest(root)
    data['arbitrary_scale']=load_json(root/'pose/report.json').get('units')=='arbitrary'
    selection=load_json(root/'prepare/selection.json')
    data.update(manifest=manifest, c2w_m=data['c2w'], K_native=data['K'],
                train_indices=np.asarray(selection['train_indices'], dtype=int),
                test_indices=np.asarray(selection['test_indices'], dtype=int))
    return data


def load_data(cfg,root,init=False):
    data=load_world_data(root)
    manifest=data['manifest']
    train,test=data['train_indices'],data['test_indices']
    fixed=load_json(cfg['normalization_file']) if cfg.get('normalization_file') else cfg.get('normalization')
    poses,K=data['c2w_m'],data['K_native']
    center,meters,scale=normalization(poses,train,fixed)
    normalized=poses.astype(np.float32).copy()
    # The reference drone run cast poses to float32 first, then translated in float64.
    source=normalized if cfg.get('normalization_cast_first',False) else poses
    normalized[:,:3,3]=(source[:,:3,3]-center)/meters
    w,h=cfg.get('train',{}).get('resolution',[640,360]);sw,sh=manifest['resolution']
    data.update(c2w_m=poses,K_native=K,c2w=normalized,K=resize_K(K,w,h,sw,sh).astype(np.float32),
        center=center.tolist(),meters_per_unit=meters,scene_scale=scale,width=w,height=h,
        group='BEST',camera_group='mixed',train_indices=train,test_indices=test,manifest=manifest)
    if init:
        with np.load(root/'fuse/initial.npz',allow_pickle=False) as z:
            data.update(points=((z['points']-center)/meters).astype(np.float32),colors=z['colors'].astype(np.float32))
    return data


def gpu_data(cfg,root,init=False):
    import torch
    import cv2
    torch.set_num_threads(int(cfg.get('threads',4)));cv2.setNumThreads(1)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for Gaussian training/evaluation')
    data=load_data(cfg,root,init)
    data['c2w'],data['K']=(torch.from_numpy(data[k]).cuda() for k in ('c2w','K'))
    image=image_loader({str(r['frame_id']):r['path'] for r in data['manifest']['frames']},
                       ignore_orientation='input_calibration' in data['manifest'])
    return data,image


def train(cfg,out,root):
    from .gaussian.train import train as fit
    if cfg.get('protocol','drone')=='phone':
        from .video.stages import gpu_phone_data
        data,images=gpu_phone_data(cfg,root)
        lookup={int(frame):i for i,frame in enumerate(data['frame_ids'])}
        image=lambda frame,w,h:images.get(lookup[frame])[0]
        dump(out/'normalization.json',data['normalization'])
    else:
        data,image=gpu_data(cfg,root,True)
    settings=dict(cfg.get('train',{}))
    if cfg.get('depth', {}).get('backend') == 'registered':
        depth_shape = np.load(root/'fuse/cache/depth_m.npy', mmap_mode='r', allow_pickle=False).shape[1:]
    else:
        depth_shape = reversed(cfg.get('depth', {}).get('resolution', [512, 288]))
    settings.setdefault('depth_shape',list(depth_shape))
    fit(data,out,root/'fuse/cache',image,settings)


def evaluate(cfg,out,root):
    import torch
    if cfg.get('protocol','drone')=='phone':
        from types import SimpleNamespace
        from .video.stages import gpu_phone_data
        from .video.evaluation import evaluate as score
        data,images=gpu_phone_data(cfg,root)
        ck=torch.load(root/'train/final.pt',map_location='cpu',weights_only=False)
        splats={key:value.cuda() for key,value in ck['splats'].items()}
        ev=cfg.get('eval',{})
        options=SimpleNamespace(omega_dir=ev.get('omega_dir'),
                                depth_windows=None if ev.get('omega_dir') else str(depth_folder(root)),
                                depth_conf_percentile=50,floater_ratio=.7,
                                aligned_steps=ev.get('alignment_steps',200),
                                aligned_width=ev.get('aligned_width',960),aligned_colour=True)
        with torch.no_grad():
            score(splats,data,images,ck['stats'],out,options)
        return
    from .evaluation.evaluate import evaluate as score
    data,image=gpu_data(cfg,root)
    ck=torch.load(root/'train/final.pt',map_location='cpu',weights_only=False)
    score(data,ck,out,image,load_json(root/'prepare/subsets.json'),cfg.get('eval',{}).get('alignment_steps',200))


def export(cfg,out,root):
    from .io.export import export_cloud, export_scene
    ex=cfg.get('export',{})
    pose_report=load_json(root/'pose/report.json')
    if ex.get('require_metric') and (pose_report['units'] != 'meters' or
                                    not (pose_report.get('scale_source') or pose_report.get('scale_assumption'))):
        raise ValueError('Metric export requires a declared scale source or recorded scale assumption; '
                         'provide metric poses and scale_source or export in scene units')
    if ex.get('representation') == 'point_cloud':
        data=load_world_data(root)
        export_cloud(root, out, data, name=ex.get('name'), subtitle=ex.get('subtitle'))
        return
    if cfg.get('protocol','drone')=='phone':
        from .video.stages import load_phone_data
        data,_=load_phone_data(cfg,root)
    else:
        data=load_data(cfg,root)
    export_scene(root,out,data,reference_drone=ex.get('reference_drone',False),name=ex.get('name'),subtitle=ex.get('subtitle'))


def run(cfg, through='export', only=None, *, repair=False):
    from .cache import run_stages
    from .config import validate

    validate(cfg)
    if through not in STAGES or (only is not None and only not in STAGES):
        raise ValueError(f'Unknown reconstruction stage; choose from {", ".join(STAGES)}')
    if only and through != 'export' and through != only:
        raise ValueError('Select a single stage with --only or a prefix with --through')
    stages = STAGES
    if cfg.get('export', {}).get('representation') == 'point_cloud':
        stages = ('prepare', 'pose', 'depth', 'fuse', 'export')
    target = only or through
    if target not in stages:
        raise ValueError(f'{target} is unavailable for point_cloud export; choose a Gaussian workflow')
    selected = stages[:stages.index(target) + 1]
    functions = dict(prepare=lambda c, o, r: prepare(c, o), pose=pose, depth=depth, fuse=fuse,
                     train=train, eval=evaluate, export=export)
    return run_stages(cfg, selected, functions, only, repair)
