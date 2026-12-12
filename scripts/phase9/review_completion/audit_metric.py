"""Independent CPU score readback of frozen stereo and Outdoor1 results."""
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
from pathlib import Path
import json
import math
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation

A=Path(__file__).resolve().parent
W=A.parents[1]
B=A.parent
F=B/'floor9_003'
O=B/'outdoor_cpu_002'
R=B/'outdoor_cpu_003'


def j(p): return json.loads(p.read_text())
def csvs(p):
    with p.open() as f: return list(csv.DictReader(f))
def hd(p):
    with p.open('rb') as f: return file_digest(f,'sha256').hexdigest()
def summary(seq,percentiles=(50,95)):
    return {'n':len(seq),'p':np.percentile(seq,percentiles).tolist() if len(seq) else None}


def floor():
    scores=defaultdict(lambda: {'states':Counter(), 'values':[], 'frames':set(), 'frame_errs':defaultdict(list)})
    same=defaultdict(dict)
    parts={'fit':(False,False,False),'pixel':(False,True,False),'distance':(False,False,True),'pixel_distance':(False,True,True),'time':(True,False,False),'time_pixel':(True,True,False),'time_distance':(True,False,True),'time_pixel_distance':(True,True,True)}
    a=j(F/'score/score_receipt.json')
    assert all(hd(F/p)==sig for p,sig in a['evidence_inputs_sha256'].items())
    with (F/'score/pixel_scores.csv').open() as fs:
        for row in csv.DictReader(fs):
            window,pair,arm,group,depth,status=(row[k] for k in ('window','pair','arm','group','stereo_z_m','status'))
            i=int(pair); z=float(depth)
            armgrp=scores[window,arm,group]; armgrp['states'][status]+=1
            if group!='outside':
                u=int(row['u']); assert parts[group]==(i>=30, not (192<=u<448),z>=3.)
            if status=='ok':
                assert int(row['lidar_hits_7x7'])>=3 and float(row['lidar_range_7x7_m'])<.25
                resid=z-float(row['lidar_z_m']); assert abs(resid-float(row['signed_stereo_minus_lidar_m']))<1e-12
                armgrp['values'].append(abs(resid)); armgrp['frames'].add(i); armgrp['frame_errs'][i].append(abs(resid))
                if group in ('time','distance') and arm in ('local_joint','vendor_deskew','vendor_scan_end'):
                    same[(window,group,arm)][(i,row['u'],row['v'])]=abs(resid)
    ledger={}; expected=j(F/'score/geometry.json')
    for window,methods in j(F/'score/gates.json').items():
        groups={}
        for method,expected_out in methods.items():
            groups[method]={}
            for group,wanted in expected_out.items():
                d=scores[window,method,group]; v=summary(d['values']); n=len(d['frames']); pp=v['p']
                gate=n>=3 and v['n']>=30 and pp[0]<=.10 and pp[1]<=.30; assert gate==wanted
                assert expected[window][method][group]['frames']==n
                assert expected[window][method][group]['denominators']['stereo_candidates']==sum(d['states'].values())
                if pp is not None: np.testing.assert_allclose(expected[window][method][group]['abs_z_m_P50_P95'],pp,atol=1e-12)
                worst=sorted(((np.percentile(e,95),i,len(e)) for i,e in d['frame_errs'].items()),reverse=True)
                groups[method][group]=dict(depth=v,frames=n,possible_frames=15 if group.startswith('time') else 30,states=dict(d['states']),gate=bool(gate),worst_frame_P95_m_pair_n=worst[0] if worst else None)
        ledger[window]=groups
    capture={}
    for name in ['high','low']:
        rows=csvs(F/name/'frame_binding.csv'); packets=csvs(F/name/'packets.csv'); fit=j(F/'score/train_fit.json')[name]; fitrows=[r for r in csvs(F/'score/train_manifest.csv') if r['window']==name]
        assert set(int(r['pair']) for r in fitrows)==set(range(30))
        assert fit['fit_plane_points']==sum(int(r['qualified_planes']) for r in fitrows)
        assert fit['fit_frames']==sum(int(r['qualified_planes'])>0 for r in fitrows)
        assert all(n==name and 0<=i<30 for n,i,_ in fit['fit_windows_pairs_and_points'])
        times=[int(r['left_device_ns'])-int(r['right_device_ns']) for r in rows]; header_to_bag=[int(r['left_record_ns'])-int(r['left_device_ns']) for r in rows];
        cal=j(F/name/'calibration.json'); left=np.asarray(cal['left']['T_camera_from_lidar_so3']); right=np.asarray(cal['right']['T_camera_from_lidar_so3']); a=-left[:3,:3].T@left[:3,3]; b=-right[:3,:3].T@right[:3,3]
        read=np.load(F/name/'deskewed.npz'); n=len(read['t_ns']); assert n==j(F/name/'capture_receipt.json')['first_returns_deskewed']==sum(int(r['usable_pose']) for r in packets)
        pairs={}
        for other in ['local_joint','vendor_scan_end']:
            for g in ['time','distance']:
                b1=same[name,g,'vendor_deskew']; b2=same[name,g,other]; shared=sorted(b1.keys()&b2.keys()); pairs[other+'__'+g]={'common':len(shared),'vendor':summary([b1[k] for k in shared]),'comparison':summary([b2[k] for k in shared])}
        capture[name]={'frames':len(rows),'common_pose':sum(r['supports_common_pose_shift_grid']=='True' for r in rows),'unique_and_paired_trigger_ids':len({int(r['stereo_sequence']) for r in rows if r['stereo_sequence']==r['trigger_sequence']}),'device_left_minus_right_ms':np.percentile(times,[0,50,100]).__truediv__(1e6).tolist(),'left_bag_minus_trigger_bag_ms':float(np.median([int(r['left_record_ns'])-int(r['trigger_record_ns']) for r in rows])/1e6),'lens_baseline_m':float(np.linalg.norm(b-a)),'optical_axes_angular_error_rel_deg':float(Rotation.from_matrix(right[:3,:3]@left[:3,:3].T).magnitude()*180/np.pi),'raw_lidar_packets':len(packets),'deskewed_echoes':n,'packet_timebase_minus_header_ns':np.percentile([int(p['timebase_ns'])-int(p['header_ns']) for p in packets],[0,50,100]).tolist(),'rms_cam0_mcu_device_exact_pairs':sum(int(p['cam0_mcu_header_minus_cam0_header_ns'])==0 for p in rows),'bag_minus_device_s':np.percentile(header_to_bag,[0,50,100]).__truediv__(1e9).tolist(),'fit_points':fit['fit_plane_points'],'fit_frames':fit['fit_frames'],'fit_joint':fit['candidates']['joint']['selected'],'same_pixels':pairs}
    optical=csvs(F/'review/vendor_optical_support.csv')
    return {'4_gate_results':ledger,'raw_and_fit':capture,'vendor_optical_support':optical}


def outdoor():
    f=j(O/'frozen_execution.json'); primary=j(O/'results.json'); ids=f['frozen_holdout']; fits=set().union(*map(set,f['fit_by_segment'].values())); reserved=set(ids); assert not fits & reserved
    clock=csvs(O/'frame_clock_inventory.csv'); hold={int(r['number']):r for r in clock if r['frozen_holdout']=='True'}
    assert set(hold)==reserved
    assert not any(hold[1060][q] for q in ['left_jpeg_sha256','right_jpeg_sha256','left_thumb','right_thumb'])
    assert not list(O.glob('*1060*.npz')) and not list((O/'frames').glob('*1060*'))
    assert all(r['fit_arm']=='' for r in hold.values())
    historical=[i for i,r in hold.items() if r['S80_RGB_training']=='True' or r['old_development_RGB']=='True' or r['old_17_sensor_holdout']=='True' or r['old_candidate_role'] in ('train','evaluation')]
    centre=csvs(O/'holdout_centres.csv'); chords=csvs(O/'holdout_chords.csv'); surface=csvs(O/'surface_by_frame.csv'); surface_groups=j(O/'surface_by_group.json')
    by_group={'early':{925,929},'bridge':{945,949,953,957},'late':{1060,1064,1068,1072,1076,1080},'all_12':reserved,'without_known_role_exposure':reserved-set(historical)}
    arms=sorted({r['arm'] for r in surface}); bands={'0.5–3':(.5,3),'3–8':(3,8),'8–20':(8,20)}
    scores=defaultdict(dict); raw=csvs(O/'surface_raw_scans.csv'); assert 1060 not in {int(r['frame']) for r in raw}
    dupe_checks={p.name:hd(p)==hd(R/p.name) for p in [*O.glob('surface_*.npz'),*O.glob('echo*.npz'),*O.glob('*.csv')] if (R/p.name).is_file()}
    for arm in arms:
        found={r['frame']:{} for r in surface if r['arm']==arm}
        for band,(lo,hi) in bands.items():
            selected={}
            for i in ids:
                q=O/f'surface_{arm}_{i:04d}.npz'; p=[r for r in surface if int(r['frame'])==i and r['arm']==arm and r['band_m']==band]; assert len(p)==1
                if not q.is_file():
                    assert i==1060 and int(p[0]['real_match_count'])==0
                    continue
                with np.load(q) as ds:
                    ranges=ds['reference_distance_m']; errors=ds['surface_residual_m']; raw_ok=(ranges>=lo)&(ranges<hi); ok=raw_ok & np.isfinite(errors); match=errors[ok]; n=int(ok.sum()); assert n==int(p[0]['real_match_count']);
                    if n: np.testing.assert_allclose(np.percentile(match,[50,95]),[float(p[0]['p50_m']),float(p[0]['p95_m'])],atol=1e-12)
                    selected[i]={'a':match,'suspect':np.count_nonzero(ok & ds['suspect_occlusion']),'sensor_supported':int(raw_ok.sum()),'state_count':dict(Counter(ds['state'].tolist()))}
            for group,group_ids in by_group.items():
                parts=[selected[i] for i in group_ids if i in selected]; vals=np.concatenate([part['a'] for part in parts]) if parts else np.empty(0); got=summary(vals); sn=sum(part['suspect'] for part in parts); nframe=sum(len(part['a'])>0 for part in parts)
                out={'match_n':got['n'],'frames_with_matches':nframe,'requested_frames':len(group_ids),'p50_p95_m':got['p'],'suspected_occlusion':int(sn),'sensor_supported':sum(part['sensor_supported'] for part in parts),'points_by_frame':{i:len(selected[i]['a']) for i in sorted(group_ids) if i in selected},'passes_one_band':bool(nframe>=3 and got['n']>=30 and got['p'][0]<=.10 and got['p'][1]<=.30)}
                if group!='without_known_role_exposure':
                    rec=[r for r in surface_groups if r['arm']==arm and r['group']==group and r['band_m']==band][0]; assert rec['point_to_independent_local_plane_m']['n']==out['match_n'] and rec['frames_with_matches']==out['frames_with_matches'] and rec['requested_frames']==out['requested_frames'] and rec['suspected_occlusion_count']==sn
                    if got['n']: np.testing.assert_allclose(got['p'],[rec['point_to_independent_local_plane_m'][key] for key in ['p50','p95']],atol=1e-12)
                scores[arm][group+'__'+band]=out
        if arm in {r['arm'] for r in centre}:
            for group,group_ids in by_group.items():
                cr=[r for r in centre if int(r['frame']) in group_ids and r['arm']==arm]
                stats={key:summary([float(r[key]) for r in cr if r[key]]) for key in ('LIO_centre_error_m','LIO_camera_rot_error_deg','RTK_antenna_error_m')}
                stats['requested_frames']=len(group_ids)
                for ref in {r['reference'] for r in chords}:
                    ch=[r for r in chords if r['arm']==arm and r['reference']==ref and int(r['frame_a']) in group_ids and int(r['frame_b']) in group_ids and r['reference_over_1m']=='True']
                    stats[ref+'__chord_error_pct']=dict(summary([abs(float(r['predicted_chord_m'])/float(r['reference_chord_m'])-1)*100 for r in ch if r['scorable']=='True']),potential_chords=len(ch))
                scores[arm][group+'__poses_chords']=stats
    db=next(p for p in primary['inputs_sha256'] if p.endswith('/database.db'))
    c=sqlite3.connect('file:'+db+'?mode=ro&immutable=1',uri=True)
    bridge=[]
    for r in [row for row in csvs(O/'pair_inventory.csv') if row['pair_group']=='bridge_endpoint' or (row['source_a']=='left_000941' and row['source_b']=='left_000962')]:
        a,b=sorted((int(r['db_image_a']),int(r['db_image_b']))); pid=2147483647*a+b
        m=c.execute('select rows from matches where pair_id=?',(pid,)).fetchone(); g=c.execute('select rows,config from two_view_geometries where pair_id=?',(pid,)).fetchone();
        bridge.append({'pair':[r['source_a'],r['source_b']],'db_matches':m,'db_inliers_config':g,'historical_shared_points':r['historical_shared_points'],'lio_cam_translation_m':r['FAST_LIO_cam_translation_m'],'vendor_cam_translation_m':r['vendor_cam_translation_m'],'RTK_antenna_translation_m':r['fixed_RTK_antenna_translation_m']})
    lc=[int(r['left_header_ns']) for r in clock]; lb=[int(r['left_record_ns']) for r in clock];
    return {'frozen_holdout':ids,'fit_frames':f['fit_by_segment'],'known_role_exposure':historical,'excluded_guard_frame':1060,'left_right_camera_metadata_present_rows':sum(bool(r['left_header_ns']) and bool(r['right_header_ns']) for r in clock),'camera_device_sampling_s':summary(np.diff(lc)/1e9,(0,50,100)),'camera_record_sampling_s':summary(np.diff(lb)/1e9,(0,50,100)),'sensor_scans_header_minus_timebase_ns':summary([int(r['header_ns'])-int(r['timebase_ns']) for r in raw],(0,50,100)),'bridge_db':bridge,'scored_scan_frame_count':len({r['frame'] for r in raw}),'scored_scan_rows':len(raw),'raw_scan_count_unique':len({r['scan_seq'] for r in raw}),'replay_raw_artifact_hashes_matching':[sum(dupe_checks.values()),len(dupe_checks)],'scores':scores}


if __name__=='__main__':
    for name,fn in [('floor9',floor),('outdoor',outdoor)]:
        (A/f'{name}_independent.json').write_text(json.dumps(fn(),indent=2)+'\n')
