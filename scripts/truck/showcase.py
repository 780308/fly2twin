"""Build a local Truck review page from completed exports and their reports."""
import argparse
import html
import json
from pathlib import Path

from PIL import Image,ImageDraw

REPO=Path(__file__).resolve().parents[2]
CSS='''body{margin:0;background:#f4f2ec;color:#1d2929;font:17px/1.6 system-ui,sans-serif}main{max-width:1000px;margin:auto;padding:36px 24px}h1{font-size:clamp(34px,5vw,62px);line-height:1.13}h2{margin:1.6em 0 .4em}video,img{display:block;width:100%;height:auto;background:#172027}video{max-height:68vh}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:.4em;border-bottom:1px solid #c8ceca}a{color:#00605c;text-underline-offset:.18em}nav{display:flex;flex-wrap:wrap;gap:1em;margin:14px 0}details{margin:1em 0}.gallery{max-width:900px}small{color:#465151}figure{margin:.8em 0}figcaption{font-size:15px;margin:.5em 0}h3{margin-bottom:.3em}'''
def read(path): return json.loads(path.read_text())


def link_source(target, path):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.is_symlink() and path.resolve()==target.resolve(): return
    if path.exists() or path.is_symlink(): raise FileExistsError(path)
    path.symlink_to(target.resolve(),target_is_directory=target.is_dir())


def publish_surface(run,dest):
    source=run/'surface'
    if dest.is_symlink():
        if dest.resolve()!=source.resolve():raise FileExistsError(dest)
        dest.unlink()
    dest.mkdir(exist_ok=True,parents=True)
    for file in source.iterdir():
        if file.is_file() and file.name!='asset.json':
            link_source(file,dest/file.name)
    index=read(source/'asset.json')
    index['source_gaussian_scene']='../asset/scene.json'
    (dest/'asset.json').write_text(json.dumps(index,indent=2)+'\n')


def curve(run,out):
    import csv
    with (run/'train/curve.csv').open() as f: rows=list(csv.DictReader(f))
    panels=Image.new('RGB',(860,290),'#f1f2ef');draw=ImageDraw.Draw(panels)
    for col,(key,name,color) in enumerate([('loss','training loss','#2d6e77'),('gaussians','Gaussian count','#9e5035')]):
        y=[float(r[key]) for r in rows];x=[int(r['step']) for r in rows];lo=min(y);hi=max(y)
        start=38+430*col; base=243
        draw.line((start,40,start,base,start+360,base),fill='#333333')
        pts=[(start+(v-x[0])/max(1,x[-1]-x[0])*356,base-(w-lo)/max(1e-8,hi-lo)*185) for v,w in zip(x,y)]
        if len(pts)>1:draw.line(pts,fill=color,width=3)
        draw.text((start,8),name,fill=color);draw.text((start,25),f'{hi:,.3f}',fill='#343a3a')
        draw.text((start,245),f'step {x[0]}',fill='#343a3a');draw.text((start+283,245),f'step {x[-1]}',fill='#343a3a')
        draw.text((start,265),f'min {lo:,.3f}',fill='#343a3a')
    panels.save(out)


def page(dest, runs, package=None):
    dest.mkdir(exist_ok=True,parents=True);link_source(REPO/'viewer',dest/'viewer')
    for name,source in [('surface.html',REPO/'scripts/truck/web/surface.html'),('surface-inspector.js',REPO/'scripts/truck/web/surface-inspector.js'),('orbit.js',REPO/'weekly/2026-11-29/vendor/OrbitControls.js')]:
        link_source(source,dest/name)
    body=['<h1>Truck 三维重建</h1>','<p>从训练机位观察车身、轮胎和遮挡边界，再沿探索路径检查这些表面在侧移后是否稳定。</p>']
    scores=[];details=[]
    for index,run in enumerate(runs):
        i=read(run/'train/identity.json'); prepared=Path(i['prepared']); label=run.name
        assert label.replace('-','').isalnum()
        scene=read(run/'export/scene.json');data=read(run/'evaluation/ply/summary.json')
        link_source(run/'export',dest/label/'asset');link_source(run/'evaluation/ply',dest/label/'eval')
        curve(run,dest/label/'curve.png')
        manifest='scene-web.json' if (run/'export/scene-web.json').is_file() else 'scene.json'
        viewer=f'viewer/?manifest=/{label}/asset/{manifest}&amp;quality=high&amp;guided=1'
        arm_name={'A':'A 公开相机','B':'B 全局求解','D':'D 增量求解','C-stills':'C-stills 官方采样图'}.get(prepared.name,prepared.name)
        method={'vggt-1b':'VGGT-1B','da3':'DA3'}.get(Path(i['fuse']).name,i['source'])
        title=html.escape(arm_name+' · '+method)
        video=[]
        if index==0:
            primary=[f'<a href="{viewer}">打开三维场景</a>']
            if (run/'surface/asset.json').is_file():
                primary.append(f'<a href="surface.html?run={label}">点击查询碰撞表面</a>')
            if package:
                link_source(package,dest/package.name)
                primary.append(f'<a href="{html.escape(package.name)}" download>下载离线资产包</a>')
            body.append('<nav>'+' '.join(primary)+'</nav>')
        if (run/'video/report.json').is_file():
            link_source(run/'video',dest/label/'video')
            vr=read(run/'video/report.json')
            video = [f'<video controls playsinline preload="metadata" src="{label}/video/walkthrough.mp4"></video>',
                     f'<p>{vr["seconds"]:g} 秒，{vr["fps"]} 帧/秒。前 {vr["exploration_begins_s"]:g} 秒沿采集机位插值，随后切换到侧移探索。<a href="{label}/video/diagnostic.jpg">查看 RGB、透明度与光轴深度</a></p>']
            if index==0:
                body += [f'<h2>{title} · 重建漫游</h2>',*video]
        scores.append(f'<tr><td>{title}</td><td>{len(i["train_ids"])}</td><td>{data["views"]}</td><td>{data["metrics"]["psnr"]["mean"]:.2f}</td><td>{data["metrics"]["ssim"]["mean"]:.4f}</td><td>{scene["gaussian_count"]:,}</td></tr>')
        parts=[f'<section><h2>{title} · 资产与固定视角</h2><nav><a href="{viewer}">进入交互场景</a><a href="{viewer}&amp;allowSoftware=1">软件渲染入口</a><a href="{label}/asset/gaussians.ply" download>下载完整 SH3 高斯</a><a href="{label}/asset/cloud.ply" download>下载融合点云</a><a href="{label}/asset/cameras.npz" download>下载相机</a><a href="{label}/asset/scene.json">坐标与尺度</a></nav>',
               '<p>用鼠标拖动转向，WASD 移动，V 切换点云，G 切换采集路径引导。相机和三维资产使用同一套任意场景单位。</p>',
               f'<details><summary>查看训练曲线与开发图</summary><img loading="lazy" src="{label}/curve.png" alt="训练损失和高斯数随更新步变化"><p>每行从左到右为照片、完整 PLY 的固定相机渲染、四倍像素误差热图。</p>']
        for name,desc in [('worst','最低'),('middle','中间'),('best','最高')]:
            row=data[name];fid=row['frame_id']
            parts.append(f'<figure><img loading="lazy" src="{label}/eval/{fid}-pair.jpg" alt="帧 {fid} 的固定视角对照"><figcaption>帧 {fid} · PSNR {row["psnr"]:.2f} dB（{desc}）</figcaption></figure>')
        parts.append(f'<a href="{label}/eval/views.csv">下载逐帧评价</a></details>')
        if video and index:
            parts+=['<details><summary>播放本组漫游</summary>',*video,'</details>']
        if (run/'surface/asset.json').is_file():
            publish_surface(run,dest/label/'surface')
            parts.append(f'<p><a href="surface.html?run={label}">查看静态碰撞表面并点击查询命中点</a> · <a href="{label}/surface/collision.obj" download>下载碰撞网格</a> · <a href="{label}/surface/raycast.jpg">查看开发机位的射线覆盖</a></p>')
            fusion=Path(i['fuse'])
            laser=fusion.parents[1]/'laser'/(fusion.name+'-mesh')
            if (laser/'summary.json').is_file():
                scan=read(laser/'summary.json')
                if scan.get('mesh_sha256')==read(run/'surface/asset.json')['sha256']:
                    for name in ['summary.json','section.jpg','precision.jpg','recall.jpg']:
                        link_source(laser/name,dest/label/'laser'/name)
                    parts.append(f'<p>激光裁剪区内 5 mm 表面 F-score 为 {scan["fscore"]:.2%}。<a href="{label}/laser/summary.json">下载工作坐标到激光米制坐标的 4×4 变换</a> · <a href="{label}/laser/section.jpg">查看激光切片</a></p>')
        parts.append('</section>');details+=parts
    body+=['<h2>固定相机开发集</h2><table><thead><tr><th>组别</th><th>训练图</th><th>开发图</th><th>PSNR / dB</th><th>SSIM</th><th>高斯数</th></tr></thead><tbody>',''.join(scores),'</tbody></table>',*details]
    (dest/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Truck 三维重建</title><style>'+CSS+'</style><main>'+''.join(body)+'</main></html>')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dest',type=Path);p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--package',type=Path)
    a=p.parse_args();page(a.dest.resolve(),[x.resolve() for x in a.runs],a.package.resolve(strict=True) if a.package else None)
