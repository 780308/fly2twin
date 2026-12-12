"""Isaac 6 active-viewport visibility and independent camera evidence on the actual TUM package."""
import json
import time

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux


def check(args, app, context, initialize, take, close, report):
    stage_path=args.package/'scene.usda'
    if not context.open_stage(str(stage_path)):
        raise RuntimeError(f'Could not open {stage_path}')
    stage=context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    meta=json.loads((args.package/'package_receipt.json').read_text())
    total=sum(len(stage.GetPrimAtPath(p).GetAttribute('positions').Get()) for p in meta['prims'])
    if total!=sum(meta['particles_per_prim']):
        raise ValueError('Particle count changed')
    field=UsdGeom.Imageable.Get(stage,'/World/TUMParticleField')
    room=UsdGeom.Imageable.Get(stage,'/World/RealRoom/Surface')
    UsdGeom.Imageable.Get(stage,'/World/DynamicRobot').MakeInvisible()
    UsdLux.DomeLight.Define(stage,'/World/TestFill').CreateIntensityAttr(375.)
    camera=UsdGeom.Camera.Define(stage,'/World/CalibratedComparison')
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(27.)
    camera.CreateFocalLengthAttr(525/640*36)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.015,30))
    op=camera.AddTransformOp()
    views=json.loads(args.camera.read_text())['views']
    records=[]
    if args.resident_sequence:
        # A moving shot keeps the asset visible. Gather all negative controls first.
        negatives={}
        field.MakeInvisible()
        room.MakeInvisible()
        for j,view in enumerate(views):
            pose=np.array(view['pose'])@np.diag([1,-1,-1,1])
            op.Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
            if j==0:
                product,rgb=initialize(camera,'calibrated_field')
            negatives[view['name']]=take(rgb,view['name']+'_off')
        field.MakeVisible()
        for j,view in enumerate(views):
            pose=np.array(view['pose'])@np.diag([1,-1,-1,1])
            op.Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
            deadline=time.monotonic()+18
            while time.monotonic()<deadline:
                app.update()
                time.sleep(.025)
            name=view['name']
            on=take(rgb,name+'_on')
            changed=int((np.amax(np.abs(on.astype(float)-negatives[name]),axis=2)>12).sum())
            records.append(dict(camera=name,changed=changed,pixels=320*240,changed_fraction=changed/(320*240)))
            (args.output/'probe_receipt.json').write_text(json.dumps(dict(report,views=records,
                particle_count=total,source_ply_sha256=meta['ply_sha256'],mode='field held visible after initial load; 18 seconds per pose',
                passed=len(records)==3 and all(r['changed_fraction']>=.15 for r in records)),indent=2)+'\n')
        close(product,rgb)
        return
    for j,view in enumerate(views):
        pose=np.array(view['pose'])@np.diag([1,-1,-1,1])
        op.Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
        if j==0:
            product,rgb=initialize(camera,'calibrated_field')
        prefix=view['name']
        field.MakeInvisible()
        room.MakeVisible()
        take(rgb,prefix+'_mesh')
        room.MakeInvisible()
        off=take(rgb,prefix+'_off')
        field.MakeVisible()
        deadline=time.monotonic()+(16 if j==0 else 2)
        while time.monotonic()<deadline:
            app.update()
            time.sleep(.025)
        on=take(rgb,prefix+'_on')
        changed=int((np.amax(np.abs(on.astype(float)-off),axis=2)>12).sum())
        records.append(dict(camera=prefix, changed=changed,pixels=320*240,changed_fraction=changed/(320*240)))
        (args.output/'probe_receipt.json').write_text(json.dumps(dict(report,views=records,
            particle_count=total,source_ply_sha256=meta['ply_sha256'],
            passed=len(records)==3 and all(r['changed_fraction']>=.15 for r in records)),indent=2)+'\n')
    close(product,rgb)
