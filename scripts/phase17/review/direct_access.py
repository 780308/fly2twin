"""Read the successful-open logs of the sealed workers and reconstruct their exact anonymous data views."""
import argparse
from pathlib import Path
import re
import cv2
import numpy as np
from .commons import K, array_sha, read, save, sha
from .crosscheck import get_fits
from .permissions import accesses
from .source import E,R17,REPO


def trace(worker):
    a=read(worker/'audit.json')
    assert a['exit']==0 and a['sha256']==sha(worker/'result')
    cmd=a['cmd']
    assert cmd[0]=='bwrap' and '--unshare-all' in cmd and '--clearenv' in cmd
    assert not any('/truth/' in v or '/scored/' in v or '/study/' in v or '/input/' in v for v in cmd)
    assert set(cmd[k+2] for k,s in enumerate(cmd) if s=='--bind')=={'/tmp/time','/tmp/opens'}
    allowed={'/usr','/opt/python','/code/entry.py','/etc/ld.so.cache'}
    extra={'SIFT':{'/code/pnp.py'},'X':{'/sys','/deps','/model/indoor.ckpt'},
           'AlexNet':{'/code/blind.py','/model/hub/checkpoints/alexnet-owt-7be5be79.pth'},
           'NetVLAD':{'/deps/hloc','/model/hub/netvlad/VGG16-NetVLAD-Pitts30K.mat'}}
    assert {cmd[k+2] for k,s in enumerate(cmd) if s=='--ro-bind'}==allowed|extra[a['kind']]
    # File descriptors resolve to isolated namespace paths, including inherited
    # /dev labels, code and input stream (stdin), with no query/data directory.
    opened={m[1] for s in (worker/'opens').read_text(errors='replace').splitlines()
            if (m:=re.search(r'= \d+<(/[^>]+)>$',s))}
    assert not any('/truth/' in v or '/scored/' in v or '/input/' in v or '/study/' in v or '/home/' in v for v in opened)
    return dict(trace=sha(worker/'opens'),input=a['input_sha256'],opened=len(opened))


def check(job, source):
    root=R17/'deploy'/job
    rgb=Path(source['query'])/'rgb'
    ref=Path(source['local'])
    cams={r['id']:r['c2w'] for r in read(Path(source['cameras']))['frames']}
    output={'rank':trace(root/'rank/features')}
    for tool in ['X','SIFT']:
        folder=root/tool
        spec=read(folder/'match/index.json')
        output[tool]=dict(native=trace(folder/'match/pixels'),pnp=accesses(folder/'pnp',{'/input/arrays.npz':folder/'arrays.npz'}))
        with np.load(folder/'arrays.npz') as array, np.load(folder/'match/matches.npz') as original:
            assert set(array.files)=={'points','counts','slots','K','poses','z','halves'}
            assert all(np.array_equal(array[k],original[k]) for k in ['points','counts','slots'])
            assert np.array_equal(array['K'],K) and not array['halves'].any()
            poses,d=array['poses'],array['z']
            assert len(spec['g'])==len(poses)==len(d)
            for g,pose,z in zip(spec['g'],poses,d,strict=True):
                assert np.array_equal(cams[g],pose) and np.array_equal(np.load(ref/'z'/(g+'.npy')),z)
    visual=root/'visual'
    layout=read(visual/'join.json')
    mapping=read(root/'pool/mapping.json')['order']
    supports=get_fits(root/'pool/pnp/support.jsonl.gz')
    files={'/input/arrays.npz':visual/'arrays.npz','/input/scene/scene.usda':REPO/'scripts/phase17/visual.usda'}
    files.update({'/input/scene/'+name:Path(source['scene'])/name for name in ('survey_visual.usdc','appearance.png')})
    with np.load(visual/'arrays.npz',allow_pickle=False) as a:
        assert set(a.files)=={'rgb','K','indices','poses','uv','is_fit','offsets','groups','half','save','external'}
        assert np.array_equal(a['K'],K)
        if a['external']:
            files.update({'/input/'+name:R17/'components'/name for name in ('libphase17_vlfeat.so','src/vlfeat/bin/glnxa64/libvl.so')})
        pose,uv,index,offsets,fit=[a[k] for k in ('poses','uv','indices','offsets','is_fit')]
        for q,img in zip(layout['names'],a['rgb'],strict=True):
            assert np.array_equal(img,cv2.imread(str(rgb/(q+'.png')))[:,:,::-1])
        for (slot,h,j) in layout['renders']:
            data=supports[slot][h+1]
            assert h==-1 and mapping[slot][1]==layout['names'][index[j]]
            assert np.array_equal(pose[j],data['estimate_c2w'])
            sl=slice(offsets[j],offsets[j+1])
            assert np.array_equal(uv[sl],data['xy'])
            selected=set(data['initial'])|set(data['final'])
            assert np.array_equal(fit[sl],[v in selected for v in data['valid']])
        assert sorted(j for slot,h,j in layout['renders'])==list(range(len(pose)))
    output.update(visual=accesses(visual/'blind',files),renders=len(pose),coordinates=len(uv),pairs=len(mapping))
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    args=p.parse_args()
    seal=read(R17/'sealed_001/seal.json')
    sources=read(R17/'scene/inputs.json')
    reports={job:check(job,sources[job.split('_')[0]]) for job in seal['jobs']}
    save(E/'review'/(args.name+'.json'),reports)
    print(len(reports),sum(v['renders'] for v in reports.values()),sum(v['coordinates'] for v in reports.values()))
