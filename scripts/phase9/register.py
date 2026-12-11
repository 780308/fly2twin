"""Collect run identifiers, commands, content identities and receipt paths; keep failed attempts."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

REPO=Path(__file__).resolve().parents[2]
BASE='2be342d9a6422910815f97c75352b26640d04d73'


def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def stamp(path):
    return datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(timespec='seconds')


def optional(path):
    return path.read_text(errors='replace').strip() if path.is_file() else ''


def first(files):
    return next((p for p in files if p.is_file()),None)


def collect(root,output):
    entries=[]
    p1_registry = REPO/'study/phase9/2026-12-11/P1_tum_long_patrol/run_registry.csv'
    with p1_registry.open() as rows:
        nav_runs = {row['run_id']:row for row in csv.DictReader(rows)}
    primary={
      'baseline_001':('sha256sum -c historical manifests + original PNG ledger','source_check.json'),
      's20_replay_001':('11 x run_stage.sh; exact commands and times under logs/*.meta','high/binding_summary.json'),
      'outdoor_inventory_001':('scripts/phase6/teaching/audit_outdoor1.py with --visual-overlap; scripts/phase9/sensors/reproduce.sh','overlap.json'),
      'sensor_reproduction_001':('bash scripts/phase9/sensors/reproduce.sh '+str(root/'sensor_reproduction_001'),'replay.log'),
      'calib_verified_001':('scripts/phase9/calibration/run.sh '+str(root/'s20_replay_001')+' '+str(root/'calib_verified_001'),'identity.txt'),
      'calib_comparison_001':('scripts/phase9/calibration/compare.py','fit_spread.json')}
    directories={p.name for p in root.iterdir() if p.is_dir() and not p.name.endswith('_record')}
    # Parent collections have separate receipts for their individual child runs.
    directories.discard('visual_t2_eng_plates')
    # Some failures predate construction of their own output directory.
    directories.update(nav_runs)
    directories.update(p.stem for p in root.glob('*.log') if re.search(r'_\d+$',p.stem))
    directories.update(p.name[:-7] for p in root.glob('*_record') if (p/'receipt.json').is_file())
    for name in sorted(directories):
        p=root/name
        nav=nav_runs.get(name,{})
        wrap=root/(name+'_record')/'receipt.json'
        rec=json.loads(wrap.read_text()) if wrap.is_file() else {}
        timefile=first([root/(name+'.time'),p/'time.txt'])
        timing=optional(timefile) if timefile else ''
        timed_cmd=re.search(r'Command being timed: "(.*)"',timing)
        spec=primary.get(name,('',''))
        witness=first([wrap,p/'physics_validation.json',p/'map_summary.json',p/'package_receipt.json',p/'route.json',
                       p/'capture_receipt.json',p/'results.json',p/'metric_alignment.json',p/'map.json',
                       p/'fit_identity.json',p/'high/summary.json',p/'surfaces.json',p/spec[1],p/'video_receipt.json',
                       p/'asset_manifest.json',p/'review.json',p/'native_media_readback.json',p/'physical_readback.json',
                       p/'pair/pair_readback.json',p/'pair_readback.json',p/'artifacts.sha256',p/'inputs.sha256',
                       p/'high/heldout_summary.json',p/'command.sh',p/'runner.log',root/(name+'.log')])
        if not witness and p.is_dir():
            witness=first(sorted(p.glob('*.json'))+sorted(p.glob('*.txt'))+sorted(p.glob('*.csv'))+sorted(p.glob('*.mp4')))
        if not witness and nav:
            witness=first([Path(key) for key in json.loads(nav['evidence_sha256_map'])])
        if not witness:
            continue
        cfg=first([p/'case_spec.json',p/'map_summary.json',p/'fit_identity.json',
                   p/'package_receipt.json',p/'inputs.sha256',p/'metric_alignment.json',p/'route.json'])
        inputs=first([p/'inputs.sha256',p/'input_depth_manifest.csv',p/'high/inputs.sha256',p/'package_receipt.json',
                      p/'fit_identity.json',p/'metric_alignment.json',p/'results.json',p/'map_summary.json',p/'identity.txt'])
        inputs = inputs or first([p/'case_spec.json',p/'high/inputs.json',p/'source_check.json',
                                  p/'map.json',p/'overlap.json',p/'artifacts.sha256',p/'engineering_source.sha256',
                                  p/'capture_receipt.json',p/'assets_reopen.json',p/'pair_readback.json',
                                  p/'s20_replay_001/high/inputs.sha256'])
        if (p/'route.json').is_file() and not inputs:
            source_map = json.loads((p/'route.json').read_text()).get('map')
            if source_map and Path(source_map).is_file():
                inputs = Path(source_map).resolve()
        if name.startswith('calib_surfaces') or name.startswith('calib_comparison'):
            inputs = inputs or first([root/'calib_heldout_002/high/inputs.json'])
        if name.startswith('eng_t0_physx') or name.startswith('eng_t2_physx'):
            cfg = p/'case_spec.json'
        env=first([p/'isaac_image_id.txt',p/'identity.txt',p/'time.txt',timefile] if timefile
                  else [p/'isaac_image_id.txt',p/'identity.txt',p/'time.txt'])
        status='recorded'
        if rec.get('exit_code') is not None:
            status='completed' if rec['exit_code']==0 else 'failed'
        if (p/'physics_validation.json').exists():
            status=json.loads((p/'physics_validation.json').read_text())['status']
        if name.startswith('nav_castle_record') and not (p/'capture_receipt.json').exists():
            status='incomplete capture'
        if name=='eng_replay_001' and (p/'pair/pair_readback.json').is_file():
            status='completed'
        if name=='nav_media_smoke_001':
            status='12-frame encoder smoke'
        log=optional(root/(name+'.log'))
        if 'Traceback (most recent call last)' in log:status='failed'
        if (p/'phase9_exception.txt').exists():status='failed'
        if name=='calib_structure_001' or name=='calib_structure_002' or name=='calib_heldout_001':status='superseded diagnostic'
        if name in ('baseline_001','s20_replay_001','outdoor_inventory_001','calib_verified_001','sensor_reproduction_001'):status='completed'
        if name=='delivery_browser_001':
            browser = json.loads((p/'browser_receipt.json').read_text())
            status = 'PASS' if len(browser['models']) == 2 and not browser['pageErrors'] else 'failed'
            witness = p/'browser_receipt.json'
            inputs = root/'delivery_001/artifacts.sha256'
        if name=='delivery_001':
            witness = p/'artifacts.sha256'
        source=rec.get('source_head') or optional(p/'source_commit.txt') or nav.get('base_git_sha') or BASE
        def relative(path):
            if not path:
                return ''
            return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)

        cmd=rec.get('command') or nav.get('command') or optional(p/'command.sh') or (timed_cmd[1] if timed_cmd else '') or spec[0]
        # Map, route and package receipts register exact parameters; shell history is not inferred.
        if name=='delivery_001':
            cmd='scripts/phase9/delivery/build.py RUN RUN/nav_castle_media_001 RUN/visual_t2_eng_composite_001 RUN/delivery_001'
        if name=='delivery_browser_001':
            cmd='source scripts/truck/env.sh && python3 -B scripts/phase9/delivery/check_browser.py RUN/delivery_001 RUN/delivery_browser_001 ../fly2twin_work/progress/.browser'
        if not cmd:
            cmd='see per-stage reproduce.md and '+relative(witness)
        entries.append(dict(run_id=name,base_source_commit=source,status=status,
            commit_provenance=('recorded' if rec.get('source_head') or optional(p/'source_commit.txt') or nav.get('base_git_sha')
                               else 'phase-start baseline; working scripts also require per-stage fingerprints'),
            start_utc=rec.get('started_at_utc') or optional(p/'start_utc.txt') or nav.get('started_utc'),finish_utc=rec.get('finished_at_utc') or optional(p/'end_utc.txt'),
            last_evidence_utc=nav.get('ended_or_last_artifact_utc') or stamp(witness),
            witness_mtime_utc=stamp(witness),command_or_recipe=cmd,
            config_or_protocol_sha256=rec.get('config_sha256') or (sha(cfg) if cfg else ''),
            input_manifest=relative(inputs) or (relative(wrap) if wrap.exists() else ''),
            input_manifest_sha256=sha(inputs) if inputs else (sha(wrap) if wrap.exists() else ''),
            env_record=relative(env) or (relative(wrap) if wrap.exists() else ''),
            stage_run_index=('P1_tum_long_patrol/run_registry.csv' if nav else
                             'P0_tum_3dgs/experiment_registry.csv' if name.startswith('visual_') else ''),
            receipt=relative(witness),receipt_sha256=sha(witness)))
    with output.open('w') as f:
        w=csv.DictWriter(f,fieldnames=entries[0],lineterminator='\n')
        w.writeheader()
        w.writerows(entries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();collect(a.root.resolve(),a.output)
