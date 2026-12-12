"""Check native PNG/solver bindings, physical telemetry, and decoded media."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

A=Path(__file__).resolve().parent
B=A.parent
W=B.parent
H=W/'phase9_20261211'
F=W.parent/'s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/ffprobe'
FF=F.with_name('ffmpeg')


def j(path): return json.loads(path.read_text())
def jl(path): return [json.loads(line) for line in path.read_text().splitlines()]
def csvs(path):
    with path.open() as f: return list(csv.DictReader(f))
def hd(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def floats(x, fields): return [float(x[f]) for f in fields]


def run_stats(path, scene):
    traj=path/f'trajectory_{scene}_patrol.csv'; contacts=path/f'contacts_{scene}_patrol.csv'; times=csvs(traj); events=j(path/'events.json')['events']; ref=j(path/'physics_validation.json');
    coords = np.array([floats(x,('x_m','y_m','z_m')) for x in times]); p=coords[:,:2]; delta=np.diff(p,axis=0); brake=[r for r in times if r['phase']=='brake'][-60:]; moving=[r for r in times if r['phase']!='settle'];
    support=sum(float(r['floor_force_N'])>.01 for r in moving); slip=[s for r in moving if max(map(abs,floats(r,('left_target_rad_s','right_target_rad_s'))))>.5 for s in floats(r,('left_slip_ratio','right_slip_ratio'))]; e=[float(r['tracking_error_m']) for r in times if r['tracking_error_m']]; ts=np.array([float(r['t_s']) for r in times]); achieved=[e for e in events if e['event']=='waypoint_reached'];
    val={'status':ref['status'],'states_n':len(times),'ticks_contiguous':all(int(r['tick'])==i for i,r in enumerate(times)),'step_time_error_s':float(np.abs(ts-np.arange(len(ts))/120).max()),'xy_length_m':float(np.hypot(*delta.T).sum()),'xyz_length_m':float(np.linalg.norm(np.diff(coords,axis=0),axis=1).sum()),'rolling_xy_length_m':float(np.hypot(*delta[np.asarray([r['phase']=='drive' for r in times[1:]])].T).sum()),'tracking_samples_n':len(e),'tracking_rmse_m':float(np.sqrt(np.square(e).mean())),'finish_xy_error_m':float(np.linalg.norm(p[-1]-ref['planned_waypoints_xy_m'][-1])),'absolute_clearance_m':min(float(r['map_swept_clearance_m']) for r in times),'settled_support':[support,len(moving)],'slip_abs_p95':float(np.percentile(np.abs(slip),95)),'slip_samples':len(slip),'terminal_speed_m_s':max(floats(r,('speed_m_s',))[0] for r in brake),'terminal_yaw_rad_s':max(abs(float(r['wz_rad_s'])) for r in brake),'contact_rows_by_kind':dict(Counter(r['kind'] for r in csvs(contacts))),'positive_nonsupport_contacts':sum(r['kind']!='ground' and float(r['normal_impulse_N_s'])>0 for r in csvs(contacts)),'events_by_type':dict(Counter(e['event'] for e in events)),'waypoints':[len(achieved),len(ref['planned_waypoints_xy_m'])-1],'min_xy':p.min(0).tolist(),'max_xy':p.max(0).tolist(),'path_unique_2m_tiles':len(set(map(tuple,(p//2).astype(int)))),'hashes':{f.name:hd(f) for f in (traj,contacts,path/'rigid_link_poses.jsonl',path/'events.json',path/'costmaps_before_after.npz')}}
    return val,times


def media(path, native_frames=None):
    m=json.loads(subprocess.check_output([str(F),'-v','error','-select_streams','v:0','-show_frames','-show_format','-show_streams','-show_entries','frame=best_effort_timestamp_time:format=duration:stream=codec_name,width,height,avg_frame_rate','-of','json',str(path)])); s=m['streams'][0]; pts=np.array([float(f['best_effort_timestamp_time']) for f in m['frames']]); x,y=map(float,s['avg_frame_rate'].split('/')); fps=x/y
    v={'sha256':hd(path),'width':s['width'],'height':s['height'],'codec':s['codec_name'],'fps':fps,'decoded_frames':len(pts),'duration_s':float(m['format']['duration']),'max_cfr_time_delta_s':float(np.abs(pts-np.arange(len(pts))/fps).max())};
    if native_frames:
        import cv2
        best=[]; count=0
        for i in sorted({0,len(pts)//4,len(pts)//2,(len(pts)*3)//4,len(pts)-1}):
            data=subprocess.check_output([str(FF),'-v','error','-i',str(path),'-vf',f'select=eq(n\\,{i})','-frames:v','1','-c:v','png','-threads','1','-f','image2pipe','-']);
            decoded=cv2.imdecode(np.frombuffer(data,dtype='u1'),cv2.IMREAD_COLOR)
            native=cv2.imread(str(native_frames[i]));
            d=np.abs(native.astype('f4')-decoded)
            best.append({'frame':i, 'abs_rgb_mae':float(d.mean()),'psnr_db':float(20*np.log10(255)-10*np.log10(np.mean(d*d)))})
        v['selected_frame_png_to_h264']=best
    return v


def native(path, scene, times, mp4, stride):
    frame=jl(path/'native_frames.jsonl'); links={r['tick']:r['links_xyzw'] for r in jl(path/'rigid_link_poses.jsonl')}; posekeys=['x_m','y_m','z_m','qx','qy','qz','qw']; ts=np.array([r['tick'] for r in frame]);
    imgpaths=[path/r['render']['file'] for r in frame];
    spec=j(path/'capture_receipt.json'); seen=int(sum(bool(r['render']['room_mesh_hits_before_robot_center_m']) for r in frame));
    ledger={'frames_n':len(frame),'ticks_first_last':[int(ts[0]),int(ts[-1])],'tick_stride_valid':np.all(np.diff(ts)==stride).item(),'camera_frames_and_shots':dict(Counter(r['render']['shot'] for r in frame)),'PNG_hash_matches':sum(hd(p)==r['render']['sha256'] for p,r in zip(imgpaths,frame)),'unique_PNG_hashes':len({r['render']['sha256'] for r in frame}),'strictly_increasing_hydra_index':bool(np.all(np.diff([r['render']['hydra_frame_number'] for r in frame])>0)),'max_csv_vs_frame_pose_error':max(float(np.max(np.abs(np.asarray(floats(times[t],posekeys))-floats(r,posekeys)))) for t,r in zip(ts,frame)),'max_links_vs_frame_pose_error':max(float(np.max(np.abs(np.asarray(links[t][name])-xyz))) for t,r in zip(ts,frame) for name,xyz in r['rigid_physx_xyzw'].items()),'max_physx_vs_live_usd_translation_m':max(float(np.linalg.norm(np.asarray(r['rigid_live_usd_xyzw'][name][:3])-xyz[:3])) for r in frame for name,xyz in r['rigid_physx_xyzw'].items()),'room_occlusions_n':seen,'outside_screen_n':sum(not all(abs(z)<=1 for z in r['render']['robot_center_ndc']) for r in frame),'max_camera_matrix_delta':max(r['render']['view_matrix_max_abs_delta'] for r in frame),'media':media(mp4,imgpaths)}
    assert ledger['frames_n']==ledger['PNG_hash_matches']==ledger['media']['decoded_frames']==spec['frame_count']
    assert ledger['max_csv_vs_frame_pose_error']==ledger['max_links_vs_frame_pose_error']==0.
    return ledger


def composite(path,times):
    refs=j(path/'composite_receipt.json'); r=jl(path/'composite_frames.jsonl');
    frames=sorted((path/'frames').glob('*.png')); assert len(frames)==len(r)
    assert all(hd(p)==row['sha256'] for p,row in zip(frames,r))
    assert all(row['actual_base_xyzw']==floats(times[row['tick']],('x_m','y_m','z_m','qx','qy','qz','qw')) for row in r)
    for p,h in refs['input_sha256'].items(): assert hd(Path(p))==h
    return {'frames_n':len(r),'ticks_first_last':[r[0]['tick'],r[-1]['tick']],'max_solver_pose_abs_delta':0.,'camera_frames':dict(Counter(str(x['camera_frame']) for x in r)),'robot_visible_n':{arm:sum(row[f'visible_robot_pixels_{arm}']>0 for row in r) for arm in ['t0','t3']},'robot_pixels_min':{arm:min(row[f'visible_robot_pixels_{arm}'] for row in r) for arm in ['t0','t3']},'robot_missing_pixels_total':{arm:sum(row['robot_silhouette_pixels']-row[f'visible_robot_pixels_{arm}'] for row in r) for arm in ['t0','t3']},'media':media(path/refs['movie'],frames)}


if __name__=='__main__':
    motion={}
    tracks={}
    for run in [H/'eng_t0_physx_001',B/'native_t0_film_001',B/'native_t3_physx_001',B/'native_t3_physx_002',*[H/f'nav_castle_physx_formal_{i:03d}' for i in range(1,5)],H/'nav_castle_record_005']:
        name=run.name; scene='castle' if 'castle' in name else 'tum'; motion[name],tracks[name]=run_stats(run,scene)
    assert all(motion[n]['hashes']==motion['eng_t0_physx_001']['hashes'] for n in ['native_t0_film_001','native_t3_physx_001','native_t3_physx_002'])
    assert all(motion[n]['hashes']==motion['nav_castle_record_005']['hashes'] for n in ['nav_castle_physx_formal_002','nav_castle_physx_formal_003','nav_castle_physx_formal_004'])
    res={'physical':motion}
    (A/'motion_independent.json').write_text(json.dumps(res,indent=2)+'\n')
    res['native_t0']=native(B/'native_t0_film_001','tum',tracks['native_t0_film_001'],B/'native_t0_media_001/tum_t0_native_physx.mp4',5)
    res['native_castle']=native(H/'nav_castle_record_005','castle',tracks['nav_castle_record_005'],H/'nav_castle_media_001/kings_hall_long_range_robot_patrol.mp4',4)
    (A/'motion_independent.json').write_text(json.dumps(res,indent=2)+'\n')
    for method in ['own-geometry','shared-measured-surface']:
        res[method]=composite(B/f'tum_t3_composite_{method}_001',tracks['native_t3_physx_001'])
    (A/'motion_independent.json').write_text(json.dumps(res,indent=2)+'\n')
