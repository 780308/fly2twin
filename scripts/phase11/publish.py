"""Prepare compact media for the dedicated Pages site or verify its public bytes."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
from pathlib import Path

work, ffmpeg = map(Path, sys.argv[1:3])
run = work/'phase11_tum_pipeline_quality_20261212/run_001'
site = work/'environment/weekly-publish/pages-tree'
root = site/'showcase/phase11'
host = 'https://780308.github.io/fly2twin/'
media = work/'phase10_tum_quality_20261212/run_001/phase10_delivery/media'
files = {'rgb':media/'tum_patrol_best_native.mp4', 'gs':media/'tum_patrol_gs_new.mp4',
         'pair':run/'paired/native_old_new.mp4', 'reconstruction':media/'tum_reconstruction_comparison.mp4'}
assets = {'rgb':site/'assets/midterm/tum.mp4','reconstruction':site/'assets/midterm/reconstruction.mp4',
          'gs':root/'media/gs.mp4','pair':root/'media/pair.mp4'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    (root/'media').mkdir(parents=True)
    html = Path('scripts/phase11/index.html').read_text()
    for name, path in assets.items():
        if name in ('rgb','reconstruction'):
            assert sha(path) == sha(files[name])
            html = html.replace('media/'+name+'.mp4','../../'+path.relative_to(site).as_posix())
        else:
            subprocess.run([ffmpeg,'-loglevel','error','-i',files[name],'-vf','scale=1280:720',
                            '-c:v','libx264','-threads','6','-crf','23','-preset','slow','-movflags','+faststart',path],check=True)
            print(path, path.stat().st_size)
    (root/'index.html').write_text(html)


def verify():
    checks = {}
    for name, path in {**assets,'page':root/'index.html'}.items():
        url = host+path.relative_to(site).as_posix()
        curl = ['curl','--noproxy','*','--retry','2','--max-time','45','-fsSL',url]
        def fetch(start):
            end = min(start+262143,path.stat().st_size-1)
            return subprocess.check_output(curl+['-r',f'{start}-{end}'])
        with ThreadPoolExecutor(max_workers=6) as pool:
            body = b''.join(pool.map(fetch,range(0,path.stat().st_size,262144)))
        if hashlib.sha256(body).hexdigest() != sha(path):
            raise ValueError(url)
        checks[name] = dict(url=url,bytes=len(body),sha256=sha(path))
        if name != 'page':
            status = subprocess.check_output(curl+['-r','0-1023','-w','%{http_code}','-o','/dev/null']).decode()
            assert status=='206',status
            subprocess.run([ffmpeg,'-v','error','-xerror','-i',path,'-f','null','-'], check=True)
            checks[name].update(range_status=status,decoded=True,original_sha256=sha(files[name]))
        print(name, len(body))
    (run/'public.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__ == '__main__':
    {'prepare':prepare,'verify':verify}[sys.argv[3]]()
