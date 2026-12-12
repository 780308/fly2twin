"""Compose full-resolution fixed-camera evidence, convergence plots and an H.264 comparison."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.phase10.training.inputs import TRAINING, RUN

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FRAMES = (29,56,70,78)


def letter(draw, xy, message, size, fill='#182b32', bold=False):
    draw.text(xy, str(message), font=ImageFont.truetype(BOLD if bold else FONT, size), fill=fill)


def rgb(path):
    with np.load(path) as data:
        value=data['rgb']
        return Image.fromarray(value if value.dtype == np.uint8 else np.rint(np.clip(value,0,1)*255).astype('u1'))


def evidence(best, dest):
    media=dest/'media'
    evidence=dest/'evidence'
    media.mkdir(parents=True,exist_ok=True)
    evidence.mkdir(parents=True,exist_ok=True)
    diagnostics=json.loads((RUN/'audit/diagnostics.json').read_text())
    pipe=subprocess.Popen([shutil.which('ffmpeg'),'-nostdin','-hide_banner','-loglevel','error','-y',
        '-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','1/3','-i','pipe:0',
        '-vf','fps=30,format=yuv420p','-c:v','libx264','-threads','4','-crf','17','-movflags','+faststart',
        str(media/'tum_reconstruction_comparison.mp4')],stdin=subprocess.PIPE)
    for frame in FRAMES:
        entry=diagnostics['known_views']['extra'][f'{frame:03d}']['crops']
        images=[rgb(folder/'extra'/f'{frame:03d}.npz') for folder in
                (TRAINING/'dev_cache', TRAINING/'references/R0', best)]
        for label,im in zip(('photo','old','new'),images):
            im.save(evidence/f'{frame:03d}_{label}.webp',lossless=True)
        for crop_index,roi in enumerate(entry):
            box=tuple(2*v for v in roi['xyxy'])
            canvas=Image.new('RGB',(1920,1080),'#f2f2ed')
            d=ImageDraw.Draw(canvas)
            letter(d,(38,18),f"TUM Freiburg1 Room  /  开发机位 {frame:03d}",33,bold=True)
            for i,(image,label) in enumerate(zip(images,('原始 RGB','阶段 IX · 完整 T3','本轮 · 完整高斯'))):
                x=i*640
                canvas.paste(image,(x,124))
                letter(d,(x+24,77),label,25)
                d.rectangle((x+box[0],124+box[1],x+box[2],124+box[3]),outline='#ffbc47',width=3)
                area=image.crop(box)
                scale=min(612/area.width,364/area.height)
                area=area.resize((round(area.width*scale),round(area.height*scale)),Image.Resampling.NEAREST)
                canvas.paste(area,(x+(640-area.width)//2,656+(364-area.height)//2))
            letter(d,(32,608),f"固定裁剪  ·  {roi['label']}    [{box[0]}, {box[1]}, {box[2]}, {box[3]}]",25)
            letter(d,(32,1024),'同一动捕相机  /  640 × 480  /  原分辨率渲染  /  未调整测试位姿与曝光',22)
            pipe.stdin.write(canvas.tobytes())
            if crop_index==0:
                canvas.thumbnail((960,540))
                canvas.save(evidence/f'detail_{frame:03d}.webp',quality=90)
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError('Reconstruction comparison encode failed')


def curves(dest):
    points=[]
    for summary in sorted(TRAINING.glob('*/score_*/summary.csv')):
        if not (summary.parent/'evaluation.json').is_file():
            continue
        info=json.loads((summary.parent/'evaluation.json').read_text())
        if not info.get('full_development_evaluation'):
            continue
        step=summary.parent.name.split('_')[-1]
        if not step.isdigit():
            continue
        rows=[r for r in csv.DictReader(summary.open()) if int(r['block'])==0 and r['arm']==info['arm']]
        if len(rows)==2:
            points.append(dict(run=summary.parents[1].name,step=int(step),
                               psnr_db=np.mean([float(r['psnr_db']) for r in rows]),
                               lpips=np.mean([float(r['lpips_alex']) for r in rows])))
    if not points:
        raise ValueError('No full paired development scores')
    with (dest/'evidence/convergence.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    canvas=Image.new('RGB',(1280,480),'#fafaf6')
    draw=ImageDraw.Draw(canvas)
    names=sorted(set(p['run'] for p in points))
    colors=['#007b72','#be5633','#536f9b','#856994','#786425','#495a63','#c77a35']
    for j,(key,title) in enumerate((('psnr_db','PSNR / dB ↑'),('lpips','LPIPS Alex ↓'))):
        x0=80+640*j
        x1=x0+512
        lo=min(p[key] for p in points);hi=max(p[key] for p in points)
        delta=max(hi-lo,.005)
        lo-=.12*delta;hi+=.12*delta
        stepmax=max(p['step'] for p in points)
        letter(draw,(x0,15),title,28,bold=True)
        for frac in (0,.25,.5,.75,1):
            y=330-245*frac
            draw.line((x0,y,x1,y),fill='#d3dad7')
            letter(draw,(x0-69,y-12),f'{lo+frac*(hi-lo):.3f}',17)
            letter(draw,(x0+frac*(x1-x0)-8,337),f'{frac*stepmax/1000:g}k',17)
        for i,name in enumerate(names):
            pts=sorted([p for p in points if p['run']==name],key=lambda p:p['step'])
            xy=[(x0+(x1-x0)*p['step']/stepmax,330-245*(p[key]-lo)/(hi-lo)) for p in pts]
            if len(xy)>1:draw.line(xy,fill=colors[i%len(colors)],width=3)
            for x,y in xy:draw.ellipse((x-4,y-4,x+4,y+4),fill=colors[i%len(colors)])
    for i,name in enumerate(names):
        x=40+(i%6)*206;y=397+32*(i//6)
        draw.line((x,y+13,x+21,y+13),fill=colors[i%len(colors)],width=4)
        letter(draw,(x+29,y),name,16)
    canvas.save(dest/'evidence/convergence.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rendered',type=Path)
    parser.add_argument('delivery',type=Path)
    a=parser.parse_args()
    evidence(a.rendered,a.delivery)
    curves(a.delivery)
