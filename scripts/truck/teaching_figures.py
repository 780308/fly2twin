"""Assemble teaching figures from the actual run's inputs, intermediate states and exports."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scripts.truck.showcase import curve

def read(p): return json.loads(p.read_text())
def strip(path,items,size):
    canvas=Image.new('RGB',(size[0]*len(items),size[1]+26),'#172426');draw=ImageDraw.Draw(canvas)
    for j,(label,p) in enumerate(items):
        with Image.open(p) as img:
            img.thumbnail(size);canvas.paste(img.convert('RGB'),(j*size[0]+(size[0]-img.width)//2,0))
        draw.text((j*size[0]+8,size[1]+6),label,fill='white')
    canvas.save(path,quality=88)

def build(run,out):
    out.mkdir(parents=True,exist_ok=True); ident=read(run/'train/identity.json');prep=Path(ident['prepared']);fuse=Path(ident['fuse'])
    m=read(prep/'manifest.json');f={r['frame_id']:prep/r['path'] for r in m['frames']}
    summ=read(run/'evaluation/ply/summary.json')
    fid=int(summ['worst']['frame_id'])
    strip(out/'training-progress.jpg',[(f'RGB | frame {fid}',f[fid]),
         *[(step,run/'evaluation'/step/f'{fid}.png') for step in ['step-2000','step-4000','ply']]],(340,200))
    strip(out/'fixed-views.jpg',[(s+' | '+str(summ[s]['frame_id']),run/'evaluation/ply'/f'{summ[s]["frame_id"]}-pair.jpg') for s in ['worst','middle','best']],(490,115))
    curve(run,out/'training-curve.png')
    diag=read(fuse/'scale.json');windows=diag['windows'];scales=[v['scale'] for v in windows.values()]
    residual=[v['trajectory_residual_rms_m'] for v in windows.values()]
    panel=Image.new('RGB',(860,330),'#f1f2ef');d=ImageDraw.Draw(panel)
    for j,(title,vals,col) in enumerate([('window scale -> work',scales,'#266977'),('trajectory RMS | work units',residual,'#b05236')]):
        x0=48+420*j;bottom=266
        y=np.array([v if v is not None else np.nan for v in vals]);valid=np.isfinite(y)
        if not valid.any():continue
        lo,hi=0,max(np.nanmax(y)*1.03,1e-5)
        d.text((x0,10),title,fill=col);d.text((x0,30),f'{hi:.3g}',fill='#273739')
        d.line((x0,51,x0,bottom,x0+355,bottom),fill='#212b2b')
        for i,v in enumerate(y):
            if not np.isfinite(v):continue
            x=x0+(i+.5)*348/len(y);yy=bottom-(v-lo)/(hi-lo)*200
            d.rectangle((x-4,yy,x+4,bottom-1),fill=col)
        d.text((x0,279),'K000',fill='#303e3f');d.text((x0+300,279),list(windows)[-1],fill='#303e3f')
    panel.save(out/'window-scales.png')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();build(a.run,a.out)
