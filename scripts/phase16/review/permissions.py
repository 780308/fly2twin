"""Check successful opened files, mounts and reconstruct exact anonymous input byte streams."""
import hashlib
import re
from pathlib import Path

import numpy as np
from .common import R, REPO, WORK, read, sha

DEVICES = {'/dev/nvidia0','/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools'}
WEIGHTS = {'X': WORK/'phase15_task_real2sim/tools/loftr/loftr_indoor.ckpt',
           'rank': WORK/'models/torch/hub/checkpoints/alexnet-owt-7be5be79.pth'}


class Sink:
    def __init__(self):
        self.digest = hashlib.sha256()
        self.count = 0

    def write(self, data):
        self.digest.update(data)
        self.count += len(data)
        return len(data)


def anonymous(path, arrays):
    record = read(path/'audit.json')
    assert record['exit'] == 0 and record['sha256'] == sha(path/'result')
    kind = record['kind']
    base = REPO.parent/'s20_work/method_baselines/environments/p1_3dgs'
    entry = {'rank':'phase13/blind.py','X':'phase15/pixels.py','SIFT':'phase15/pixels.py',
             'solve':'phase15/solve.py','PnP':'phase16/lift.py','AlexNet':'phase16/alex.py','NetVLAD':'phase16/vpr.py'}[kind]
    expected = {'/usr':'/usr','/etc/ld.so.cache':'/etc/ld.so.cache','/opt/python':str(base),
                '/code/entry.py':str(REPO/'scripts'/entry)}
    if kind in ('SIFT','solve','PnP'):
        expected['/code/pnp.py'] = str(REPO/'scripts/phase14/localize/pnp.py')
    if kind == 'PnP':
        expected['/code/solve.py'] = str(REPO/'scripts/phase15/solve.py')
    if kind == 'rank':
        expected['/model/hub/checkpoints/'+WEIGHTS[kind].name] = str(WEIGHTS[kind])
    if kind == 'AlexNet':
        expected['/code/blind.py'] = str(REPO/'scripts/phase13/blind.py')
        expected['/model/hub/checkpoints/'+WEIGHTS['rank'].name] = str(WEIGHTS['rank'])
    if kind == 'NetVLAD':
        ext=R/'external/vpr_d61b642'
        model='VGG16-NetVLAD-Pitts30K.mat'
        expected['/deps/hloc'] = str(ext/'hloc-src/hloc')
        expected['/model/hub/netvlad/'+model] = str(ext/'torch/hub/netvlad'/model)
    if kind == 'X':
        expected.update({'/model/indoor.ckpt':str(WEIGHTS[kind]),'/sys':'/sys',
                         '/deps':str(WORK/'phase15_task_real2sim/tools/kornia')})
    cmd = record['cmd']
    assert cmd[0] == 'bwrap' and '--unshare-all' in cmd and '--clearenv' in cmd
    mounts = {cmd[i+2]:cmd[i+1] for i, word in enumerate(cmd) if word == '--ro-bind'}
    assert mounts == expected, (mounts,expected)
    rw = {cmd[i+2]:cmd[i+1] for i, word in enumerate(cmd) if word == '--bind'}
    assert rw == {'/tmp/'+n:str(path/n) for n in ('time','opens')}, rw
    dev = {cmd[i+1] for i, word in enumerate(cmd) if word == '--dev-bind'}
    assert dev == (DEVICES if kind == 'X' else set())
    actual = (path/'opens').read_text()
    assert '/code/entry.py' in actual
    absolute = re.findall(r'= \d+<(/[^>]+)>', actual)
    roots = {Path(p).parts[1] for p in absolute if len(Path(p).parts) > 1}
    assert absolute and roots <= {'usr','etc','opt','proc','sys','dev','tmp','code','deps','model','lib','lib64'}, roots
    for src, digest in record['source'].items():
        assert sha(Path(src)) == digest, src
    sink = Sink()
    shapes = []
    for array in arrays:
        shapes.append(list(array.shape))
        np.save(sink, array, allow_pickle=False)
    assert sink.digest.hexdigest() == record['input_sha256'] and sink.count == record['input_bytes'], path
    assert shapes == record['shapes']
    return record['input_sha256']
