"""Build a portable review copy with full resolution native takes and USD assets."""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from scripts.phase11.publish import files, run, media, work

study = Path('study/phase11')
root = run/'phase11_delivery'
archive = run/'fly2twin_phase11_offline.zip'
old = media.parent.parent


def identify(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1<<20), b''):
            digest.update(chunk)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def copy(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    if identify(source) != identify(target):
        raise ValueError(source)


def prepare():
    root.mkdir(exist_ok=True)
    copy(Path('scripts/phase11/index.html'),root/'index.html')
    for name,path in files.items():
        copy(path,root/'media'/f'{name}.mp4')
    copy(run/'verified/media/native_clean.mp4',root/'media/RGB-color-native.mp4')
    for filename in ['best_full_gaussians.ply','camera_and_scale.json','cameras.npz']:
        copy(media.parent/'model'/filename,root/'model'/filename)
    for name in ['texture_lineage','film_metrics','film_cameras','film_dev_cameras','comparison']:
        copy(media.parent/'evidence'/f'{name}.json',root/'phase10'/f'{name}.json')
    copy(media.parent/'evidence/visual_blocks.csv',root/'phase10/visual_blocks.csv')
    for arm in ['M-RGB','M-GS-new','RGB-color']:
        take = old/'film/formal/takes'/arm
        stage = media.parent/'isaac'
        if arm == 'M-GS-new':
            stage = stage/arm
        if arm == 'RGB-color':
            take = run/'native/RGB-color-film'
            stage = run/'surface/M-RGB/C-color/C-color-M-RGB'
        for path in stage.iterdir():
            if path.is_file():
                copy(path,root/'isaac'/arm/path.name)
        for filename in ['film_config.json','native_frames.jsonl','physics_validation.json','trajectory_tum_patrol.csv',
                         'contacts_tum_patrol.csv','capture_receipt.json','rigid_link_poses.jsonl']:
            copy(take/filename,root/'takes'/arm/filename)
        receipt = json.loads((take/'physics_validation.json').read_text())
        for name,digest in receipt['stage_assets_sha256'].items():
            if identify(root/'isaac'/arm/name)['sha256'] != digest:
                raise ValueError((name, arm))
    for path in (root/'media').glob('*.mp4'):
        subprocess.run([sys.argv[2],'-v','error','-xerror','-i',path,'-f','null','-'],check=True)


def finish():
    public = json.loads((run/'public.json').read_text())
    for folder in ['scripts/phase11','docs/pipeline','study/phase11']:
        shutil.copytree(folder,root/folder,ignore=shutil.ignore_patterns('__pycache__','delivery.json'))
    entries = {str(p.relative_to(root)):identify(p) for p in sorted(root.rglob('*')) if p.is_file()}
    report = dict(local_runtime_only=False,public=public,local_root=str(root),
        implementation=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        provenance={'rgb':'Phase X M-RGB C0','gs':'Phase X M-GS-new H2 C0','pair':'M-RGB C0 vs RGB-color, ticks 0:4:2404',
                    'RGB-color-native':'Phase XI C-color, RGB, Isaac Sim 5','reconstruction':'Phase X R0 vs H2 direct GS'},
        offline_only=['original resolution pair and RGB-color-native','USD','PLY','take ledgers'],
        media_and_assets={k:v for k,v in entries.items() if k.startswith(('model/','isaac/','takes/','media/','index.html'))})
    (root/'delivery.json').write_text(json.dumps(report,indent=2)+'\n')
    entries['delivery.json']=identify(root/'delivery.json')
    copy(root/'delivery.json', root/study/'delivery.json')
    entries[str(study/'delivery.json')] = identify(root/study/'delivery.json')
    (root/'SHA256SUMS').write_text(''.join(f"{v['sha256']}  {k}\n" for k,v in entries.items()))
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                z.write(path,path.relative_to(run))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    report['offline_zip'] = dict(path=str(archive),**identify(archive))
    (study/'delivery.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    {'prepare':prepare,'finish':finish}[sys.argv[3]]()
