"""Independently reconstruct every released RGB from the locked GLB, including encoded bytes."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scripts.phase15.room_sensor import Room
from .common import EVIDENCE, K, NEW, PREP, R, REPO, publish, read, rgb, rows, sha
from .confirmation import authorized_scored


def main():
    folder,ids=authorized_scored('confirm_001')
    spec=read(EVIDENCE/'locks/confirmation.json')
    original=PREP/'source/skokloster-castle.glb'
    receipt=read(folder/'release_receipt.json')
    assert receipt['freeze_commit']=='373ebd2fb6b5d097d211303da716733f975d7f5b'
    assert receipt['manifest_sha256']==sha(folder/'manifest.json')
    assert receipt['renderer_receipt_sha256']==sha(folder/'render_receipt.json')
    assert receipt['reads_sha256']==sha(folder/'reads.json')
    assert receipt['source_sha256']==sha(original) and receipt['geometry_sha256']==sha(NEW/'geometry.json')
    reads=read(folder/'reads.json')
    opened={p:Path(v['source']) for p,v in reads['data_read_only'].items()}
    assert opened=={'/input/room.glb':original,'/input/poses.json':NEW/'poses.json'}
    assert sha(folder/'open.trace')==reads['trace_sha256']
    assert all(sha(opened[k])==v['sha256'] for k,v in reads['data_read_only'].items())
    manifest=rows(folder/'manifest.json')
    assert sorted(manifest)==ids and all(set(v)=={'id','rgb','sha256'} for v in manifest.values())
    assert set(p.name for p in (folder/'rgb').iterdir())=={k+'.png' for k in ids}
    assert not (folder/'z').exists() and not (folder/'depth').exists()
    cameras=rows(NEW/'poses.json')
    renderer=Room(original,color=True)
    replay={}
    for q in ids:
        image,_=renderer.render(K,np.asarray(cameras[q]['c2w']))
        assert np.array_equal(image,rgb(folder,q))
        encoded=BytesIO()
        Image.fromarray(image).save(encoded,format='PNG',compress_level=1)
        digest=sha256(encoded.getbuffer()).hexdigest()
        assert digest==sha(folder/manifest[q]['rgb'])==manifest[q]['sha256']['rgb']
        replay[q]=digest
    root=R/'room/confirm_001'
    seal=read(root/'all_blind.json')
    authorized=spec['release']
    locked_at=int(subprocess.check_output(['git','show','-s','--format=%ct',receipt['freeze_commit']],cwd=REPO))
    from datetime import datetime
    render_done=read(folder/'render_receipt.json')['finished']
    assert locked_at<=datetime.fromisoformat(render_done).timestamp()
    assert seal['sealed']>=render_done
    assert all(read(root/'choice'/tag/'seal.json')['ended']<=seal['sealed'] for tag in spec['series'])
    publish('holdout_release',dict(commit=receipt['freeze_commit'],source_sha256=receipt['source_sha256'],
            geometry_sha256=receipt['geometry_sha256'],recreated_encoded_sha256=replay,unsealed_series=len(spec['series']),
            data_mounts=sorted(opened),render_completed=render_done,blind_sealed=seal['sealed']))


if __name__=='__main__':
    main()
