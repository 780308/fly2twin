"""Package the selected visual and static collision scene as a self-contained local site."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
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


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('target',type=Path)
    a=p.parse_args();package(a.run.resolve(),a.target.resolve())
