"""Package the selected visual and static collision scene as a self-contained local site."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request,urlopen
from zipfile import ZIP_DEFLATED,ZipFile

from recon.io.common import digest,dump
from scripts.truck.showcase import REPO,page


def package(run,target):
    target.parent.mkdir(exist_ok=True,parents=True);tmp=target.with_suffix('.partial')
    with TemporaryDirectory(dir=target.parent) as td:
        stage=Path(td);page(stage,[run])
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=3) as archive:
            for root,dirs,files in os.walk(stage,followlinks=True):
                dirs[:]=[n for n in dirs if n not in ('__pycache__','node_modules','.git','tools','types')]
                for name in sorted(files):
                    src=Path(root)/name
                    if src.suffix in ('.pyc','.map','.ts') or not src.is_file():continue
                    archive.write(src,src.relative_to(stage))
            archive.write(REPO/'scripts/reproduction/round2_serve.py','serve.py')
            archive.writestr('README.md',f'''# Truck 本地资产包

在解压目录运行 `python3 serve.py --port 8767`，打开 http://127.0.0.1:8767/ 。只需 Python 3 和支持 WebGL 2 的浏览器。服务从解压目录读取网页、视频、点云、高斯与静态表面。

`{run.name}/asset/gaussians.ply` 保存完整 SH3 外观。`cloud.ply` 是融合几何，`cameras.npz` 提供帧号、整数像素中心内参及 c2w。坐标说明见 `scene.json`。文件中的服务器训练路径用于追溯，浏览器从包内相对路径加载导出模型。

`{run.name}/surface/collision.obj` 是静态碰撞网格，`surface.ply` 携带顶点颜色。射线的命中、缺测和表面处理记录在同目录。空间单位为重建工作单位。
''')
    with ZipFile(tmp) as z:
        bad=z.testzip()
        if bad:raise ValueError('ZIP CRC invalid: '+bad)
        required=['index.html','serve.py','viewer/vendor/three/build/three.core.js',run.name+'/asset/gaussians.ply',
            run.name+'/asset/high.spz',run.name+'/video/walkthrough.mp4',run.name+'/surface/collision.obj']
        if set(required)-set(z.namelist()):raise ValueError('Missing required packaged asset')
        total=len(z.namelist())
    tmp.replace(target);dump(target.with_suffix('.json'),dict(files=total,bytes=target.stat().st_size,sha256=digest(target),
        run=run.name,zip_crc='all members verified',original_gaussians_sha256=digest(run/'export/gaussians.ply')))


def reopen(run,target):
    """Start the extracted site's own server and follow the published asset paths."""
    with TemporaryDirectory(dir=target.parent) as td:
        root=Path(td)
        with ZipFile(target) as z:z.extractall(root)
        proc=subprocess.Popen([sys.executable,'serve.py','--port','0'],cwd=root,stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL,text=True)
        try:
            base=proc.stdout.readline().strip().removesuffix('index.html')
            if not base.startswith('http://127.0.0.1:'):
                raise RuntimeError('Offline package server did not start')
            def fetch(path):
                with urlopen(base+path,timeout=20) as response:return response.read()
            prefix=run.name+'/'
            scene=json.loads(fetch(prefix+'asset/scene-web.json'))
            for name in ['index.html','surface.html','surface-inspector.js','viewer/vendor/three/build/three.core.js',
                         prefix+'asset/'+scene['web_assets']['high']]:
                if not fetch(name):raise ValueError('Empty offline resource: '+name)
            with urlopen(Request(base+prefix+'video/walkthrough.mp4',headers={'Range':'bytes=8192-8391'})) as video:
                if video.status!=206 or len(video.read())!=200:raise ValueError('Offline video seeking failed')
            full=digest(root/prefix/'asset/gaussians.ply')
            expected=json.loads((run/'evaluation/ply/reload.json').read_text())['source_sha256']
            if full!=expected:raise ValueError('Offline PLY differs from the independently rendered model')
            mesh=digest(root/prefix/'surface/collision.obj')
            surface=json.loads(fetch(prefix+'surface/asset.json'))
            if mesh!=surface['sha256']:raise ValueError('Offline OBJ mismatch')
            scene_path=(root/prefix/'surface'/surface['source_gaussian_scene']).resolve(strict=True)
            if scene_path!=(root/prefix/'asset/scene.json'):raise ValueError('Offline surface points to another scene')
            scan=root/prefix/'laser/summary.json'
            if scan.is_file() and json.loads(fetch(prefix+'laser/summary.json'))['mesh_sha256']!=mesh:
                raise ValueError('Offline laser transform does not match the collision mesh')
            dump(target.with_name(target.stem+'-reopen.json'),dict(zip_sha256=digest(target),range_seek=True,
                 gaussians=scene['gaussian_count'],full_sha256=full,collision_sha256=mesh,scan_transform=scan.is_file()))
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('target',type=Path)
    p.add_argument('--reopen',action='store_true')
    a=p.parse_args();package(a.run.resolve(),a.target.resolve())
    if a.reopen:reopen(a.run.resolve(),a.target.resolve())
