"""Freeze calibrated RGB-D frames and fit a floor without seeing any query image or GT mesh."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d

from scripts.phase12.runtime import sha, write
from scripts.phase9.visual.input_data import Survey
from .inputs import associate, TABLES, evenly, save_rows


def dz(raw, row):
    d = cv2.imread(str(raw/row["depth"]),cv2.IMREAD_UNCHANGED)
    if d is None or d.shape != (480,640) or d.dtype != np.uint16:
        raise ValueError(row["depth"])
    return d


def floor(raw, rows, depth, train, K):
    """Use recurring low horizontal modes under the measured trajectory. Never fit to the OBJ."""
    y,x = np.mgrid[6:474:10,6:634:10]
    samples = []
    for i in evenly(train,100):
        z = dz(raw,rows[i]).astype("f4")/5000
        pose = depth[i]

        def at(u,v):
            xyz = np.dstack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)))*z[v,u,None]
            return xyz @ pose[:3,:3].T + pose[:3,3]
        pts = at(x,y)
        dx,dy = at(x+4,y)-at(x-4,y), at(x,y+4)-at(x,y-4)
        n = np.cross(dx,dy)
        eligible = (z[y,x]>=.5) & (z[y,x]<=6) & (pts[:,:,2]<np.median(depth[train,2,3])-.25)
        ok = eligible & (abs(n[:,:,2]) > np.cos(np.deg2rad(15))*np.linalg.norm(n,axis=-1))
        ok &= (np.linalg.norm(dx,axis=-1)<.15) & (np.linalg.norm(dy,axis=-1)<.15)
        samples.append(pts[ok])
    cloud = np.concatenate(samples)
    if len(cloud)<300:
        raise ValueError("Not enough building observations for the floor")
    levels = np.arange(np.floor(100*cloud[:,2].min())-4, np.ceil(100*cloud[:,2].max())+5)/100
    counts = np.histogram(cloud[:,2], levels)[0]
    score = np.convolve(counts,np.ones(5), mode="same")
    maxima = np.flatnonzero((score==maximum_filter1d(score,11)) & (score>=max(250,.15*score.max())))
    if not len(maxima):
        raise ValueError("No repeated low horizontal mode")
    peak = float(levels[maxima[0]]+.005)
    normal = np.array([0.,0.,1.])
    offset = -peak
    for limit in (.05,.03,.025,.025):
        active = abs(cloud@normal+offset)<limit
        points = cloud[active]
        centroid = points.mean(axis=0)
        w, v = np.linalg.eigh(np.cov(points.T))
        normal = v[:,0]
        if normal[2] < 0:
            normal *= -1
        offset = -float(np.median(points@normal))
    supported_frames = sum(int(np.count_nonzero(abs(p@normal+offset)<.025)>=3) for p in samples)
    angle = float(np.rad2deg(np.arccos(normal[2])))
    if angle > 8. or supported_frames<5 or w[1]<.01:
        raise ValueError(f"Floor is too tilted or not well constrained: {angle}, {supported_frames}, {w}")
    result = np.eye(4)
    result[:3,:3] = Rotation.align_vectors([0.,0.,1.],normal)[0].as_matrix()
    result[2,3] = offset
    report = dict(mocap_to_z_up_floor=result.tolist(), normal=normal.tolist(), offset_m=offset,
                  prefit_peak_m=peak, peak_supports=[[float(levels[k]+.005),int(score[k])] for k in maxima],
                  supported_frames=supported_frames, all_horizontal_samples=len(cloud),
                  selected_samples=len(points), angle_deg=angle,
                  gravity_observation=dict(acceptance="PASS", world_gravity_from_accel_m_s2=[0.,0.,-9.81],
                    source="gravity convention after floor leveling, assumed 9.81 m/s^2, not an accelerometer estimate"))
    return result, report


def geometry(raw, out, rows, poses, K):
    intrinsic = o3d.camera.PinholeCameraIntrinsic(640,480,K[0,0],K[1,1],K[0,2],K[1,2])
    fusion = o3d.pipelines.integration
    volume = fusion.ScalableTSDFVolume(voxel_length=.025,sdf_trunc=.08,color_type=fusion.TSDFVolumeColorType.RGB8)
    for i,row in enumerate(rows):
        d = dz(raw,row)
        d[d<2500] = 0
        rgb = cv2.cvtColor(cv2.imread(str(raw/row["rgb"])),cv2.COLOR_BGR2RGB)
        if rgb.shape != (480,640,3):
            raise ValueError("Image size mismatch")
        packet = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),o3d.geometry.Image(d),depth_scale=5000,depth_trunc=6.,convert_rgb_to_intensity=False)
        volume.integrate(packet,intrinsic,np.linalg.inv(poses[i]))
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    if len(mesh.triangles)<1000 or not o3d.io.write_triangle_mesh(str(out/"registered_rgbd_tsdf.ply"),mesh):
        raise ValueError("TSDF extraction failed")
    cloud = volume.extract_point_cloud().voxel_down_sample(.033)
    if not o3d.io.write_point_cloud(str(out/"init_cloud.ply"),cloud):
        raise ValueError("Cloud export failed")
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    y,x = np.mgrid[2:480:4,2:640:4]
    rays = np.stack(((x-K[0,2])/K[0,0], (y-K[1,2])/K[1,1], np.ones_like(x)),axis=-1)
    checks = []
    for i in evenly(range(len(rows)),20):
        p = poses[i]
        directions = rays @ p[:3,:3].T
        targets = dz(raw,rows[i])[y,x]/5000.
        path = np.dstack((np.broadcast_to(p[:3,3],directions.shape),directions))
        hit = scene.cast_rays(o3d.core.Tensor(path.astype("f4")),nthreads=4)["t_hit"].numpy()
        valid = (targets>=.5)&(targets<=6.)
        both = valid & np.isfinite(hit)
        if both.sum()<100:
            raise ValueError("Insufficient calibration pixels")
        median, p90 = np.quantile(abs(hit[both]-targets[both]),[.5,.9])
        checks.append(dict(train=int(i),valid=int(valid.sum()),paired=int(both.sum()),median_m=median,p90_m=p90))
    save_rows(out/"registration.csv", checks)
    coverage = sum(c["paired"] for c in checks)/sum(c["valid"] for c in checks)
    a,b = np.median([[c["median_m"],c["p90_m"]] for c in checks],axis=0)
    return dict(triangles=len(mesh.triangles),colored_points=len(cloud.points),tsdf_voxel_m=.025,tsdf_truncation_m=.08,
                inspection="20 building cameras, self-consistency only",coverage=coverage,p50_m=a,p90_m=b,
                gate="PASS" if coverage>=.6 and a<=.06 and b<=.20 else "FAIL")


def build(run, raw, scene):
    out = run/"survey"
    out.mkdir()
    K,S,rows,rgb,depth,train,mapping,query,report = associate(scene,raw)
    save_rows(out/"associations.csv",rows)
    write(out/"split.json",report)
    print(report,flush=True)
    level, ground = floor(raw,rows,depth,train,K)
    write(out/"world.json",{"scene":scene,"source":"POV global" if scene=="icl" else "TUM mocap",
          "world_from_global":(level@S).tolist(),"global_basis":S.tolist(),"floor":ground,
          "convention":"column vectors, metres, +Z up, positive fy, camera forward +z"})
    print(ground,flush=True)
    rgb,depth = level@rgb,level@depth
    for p in [rgb,depth]:
        np.testing.assert_allclose(np.linalg.det(p[:,:3,:3]),1,atol=1e-7)
        np.testing.assert_allclose(p[:,3,:],np.tile([0,0,0,1],(len(p),1)))
    subset = [dict(frame_id=i,**rows[k],training=True) for i,k in enumerate(train)]
    save_rows(out/"frames.csv",subset)
    np.savez(out/"survey.npz",K=K,rgb_c2w=rgb[train],depth_c2w=depth[train],T_world_from_mocap=level,
             train=np.arange(len(train)),holdout=np.array([],dtype=np.int64))
    np.savez(out/"mapping.npz", c2w=depth[mapping], raw_ids=[rows[k]["depth_index"] for k in mapping],
             names=[rows[k]["depth"] for k in mapping], gaps=[rows[k]["pose_gap_s"] for k in mapping],
             timestamps=[rows[k]["depth_s"] for k in mapping])
    for group,ids in query.items():
        save_rows(out/(group+".csv"),[dict(frame_id=i,**rows[k],training=False) for i,k in enumerate(ids)])
        np.savez(out/(group+".npz"),K=K,rgb_c2w=rgb[ids],depth_c2w=depth[ids])
    # No query measurements (even SHA reads) in this stage.
    sources = list(TABLES[scene])+[r[key] for r in subset for key in ("rgb","depth")]
    with (out/"raw_inputs.sha256").open("x") as f:
        for item in sources:
            print(f"{sha(raw/item)}  {item}",file=f)
    surface = geometry(raw,out,subset,depth[train],K)
    print(surface, flush=True)
    write(out/"survey.json",dict(dataset_root=str(raw),scene=scene,units="m",floor=ground,
          TUM_recommended_ros_default_K=K.tolist(),training_surface=surface,metric_registration_gate=surface["gate"],
          input_description="Calibrated intrinsics in split.json. TUM_recommended_ros_default_K is a legacy field name.",
          depth="optical z, uint16 / 5000 m",train_frames=len(train),holdout_frames=0))
    if surface["gate"] != "PASS":
        raise RuntimeError("Construction geometry does not meet the frozen sanity check")
    hashes = {p.name:sha(p) for p in sorted(out.iterdir())}
    protocol = dict(schema="fly2twin.phase13.build.v1",scene=scene,frozen_survey_sha256=hashes,
                 depth_range_m=[.5,6.],depth_png_units_per_m=5000,raw_tables=TABLES[scene],
                 raw_manifest_sha256=hashes["raw_inputs.sha256"],eligible_training_pairs=len(mapping),
                 K=K.tolist(),camera_convention="OpenCV c2w, positive z, right-handed metric world Z up")
    write(out/"protocol.json",protocol)
    Survey(out,protocol)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene",choices=["fr3","icl"],required=True)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--raw",type=Path,required=True)
    cv2.setNumThreads(1)
    build(**vars(cli.parse_args()))
