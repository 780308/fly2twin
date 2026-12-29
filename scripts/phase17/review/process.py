"""Dispatch independent least-privilege workers, authenticate inputs and seal successful opens."""
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
from .commons import save, sha


def isolate(directory, mode, files, library=None):
    directory.mkdir(mode=0o700)
    out = directory/'products'
    out.mkdir()
    trace = directory/'open.trace'
    trace.touch()
    prefix, base = Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()
    root = Path(__file__).parent.resolve()
    cmd = ['bwrap', '--unshare-all', '--new-session', '--die-with-parent', '--clearenv',
           '--proc', '/proc', '--tmpfs', '/tmp', '--dev', '/dev', '--symlink', 'usr/bin', '/bin',
           '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64']
    software = {str(p): p for p in (Path('/usr'), Path('/etc/ld.so.cache'), prefix, base)}
    names = ['commons', 'worker'] + (['fit'] if mode == 'fit' else ['render', 'visual'])
    software.update({'/code/review/'+k+'.py': root/(k+'.py') for k in names})
    if mode == 'visual':
        software['/code/reviewer.so'] = library
        software['/usd'] = Path(os.environ['PYTHONPATH'])
    for dest, src in {**software, **files}.items():
        cmd.extend(['--ro-bind', str(src), dest])
    for k, v in dict(HOME='/tmp', PATH='/usr/bin:/bin', PYTHONPATH='/code:/usd', LC_ALL='C.UTF-8',
                     OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4', PXR_WORK_THREAD_LIMIT='4',
                     CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', NUMEXPR_NUM_THREADS='1').items():
        cmd.extend(['--setenv', k, v])
    cmd.extend(['--bind', str(out), '/output', '--bind', str(trace), '/tmp/opens', '--chdir', '/code',
                '--', 'strace', '-f', '-qq', '-yy', '-z', '-s', '1024', '-e', 'trace=open,openat,openat2',
                '-o', '/tmp/opens', sys.executable, '-B', '-m', 'review.worker', mode])
    started = monotonic()
    save(directory/'launch.json', dict(command=cmd, pid=os.getpid(), mode=mode,
                                       inputs={dst: sha(src) for dst, src in files.items()}))
    with (directory/'worker.log').open('xb') as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f'Worker exit {p.returncode}, {directory}/worker.log')
    opened = set()
    for line in trace.read_text().splitlines():
        match = re.search(r'= \d+<(/[^>]+)>$', line)
        if match:
            name = match[1]
            assert name.split('/')[1] in {'input','output','code','usr','home','opt','tmp','proc','dev','etc',
                                          'usd','lib','lib64','sys'}, name
            if name.startswith('/home/'):
                assert any(Path(name).is_relative_to(k) for k in (prefix,base)), name
            if name.startswith('/input/') and name != '/input/scene':
                opened.add(name)
    wanted = set(files)
    assert opened == wanted, (opened-wanted, wanted-opened)
    receipt = dict(exit=0, seconds=monotonic()-started, trace_sha=sha(trace),
                   inputs={k: sha(v) for k, v in files.items()},
                   modules={p.name: sha(p) for p in software.values() if Path(p).is_file()},
                   outputs={p.name: sha(p) for p in sorted(out.iterdir())})
    save(directory/'sealed.json', receipt)
    return receipt
