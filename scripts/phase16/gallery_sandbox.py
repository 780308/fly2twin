"""Networkless CPU process with exact experiment-file mounts and an open-file receipt."""

import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from scripts.phase12.runtime import DEFAULT, REPO, config, write, sha


SYSTEM_OPEN = re.compile(r"\s=\s\d+<([^>]+)>$")


def require_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return path.resolve(strict=True)


def run_isolated(out, entry, argv, inputs, *, public=False):
    """Mount only declared input files. Leave failed attempts in their pending directory."""
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    inputs = {destination: require_file(source) for destination, source in inputs.items()}
    if any(not name.startswith('/input/') or '..' in Path(name).parts for name in inputs):
        raise ValueError('Invalid sandbox input destination')
    cfg = config(DEFAULT)
    prefix, base = Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()
    executable = Path(os.path.abspath(sys.executable))
    if not executable.is_relative_to(prefix) or not executable.resolve().is_relative_to(base):
        raise ValueError('Use the configured self-contained CPU environment')
    work = out.with_name(out.name + '.pending')
    if any(out == path or out in path.parents or work in path.parents for path in inputs.values()):
        raise ValueError('Output and input trees overlap')
    work.mkdir(parents=True, mode=0o700)
    products = work / 'products'
    products.mkdir(mode=0o700)
    trace = work / 'open.trace'
    trace.touch(mode=0o600)
    software = {str(path): path for path in (Path('/usr'), Path('/etc/ld.so.cache'), prefix, base)}
    software.update({f'/app/{name}': REPO / name for name in ('scripts', 'recon', 'recon_core')})
    software['/usd'] = Path(cfg['usd'])
    command = [
        'bwrap', '--unshare-all', '--new-session', '--die-with-parent', '--clearenv',
        '--proc', '/proc', '--tmpfs', '/tmp', '--dev', '/dev', '--symlink', 'usr/bin', '/bin',
        '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
    ]
    for destination, source in {**software, **inputs}.items():
        command.extend(('--ro-bind', str(source), destination))
    for key, value in {
        'HOME': '/tmp', 'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8',
        'PYTHONPATH': '/app:/usd', 'PYTHONNOUSERSITE': '1', 'CUDA_VISIBLE_DEVICES': '',
        'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4',
        'NUMEXPR_NUM_THREADS': '1', 'PXR_WORK_THREAD_LIMIT': '4',
    }.items():
        command.extend(('--setenv', key, value))
    command.extend((
        '--bind', str(products), '/output', '--bind', str(trace), '/tmp/open.trace',
        '--chdir', '/app', '--', 'strace', '-f', '-qq', '-yy', '-z', '-s', '1024',
        '-e', 'trace=open,openat,openat2', '-o', '/tmp/open.trace',
        str(executable), '-B', '-s', '-m', entry, *argv,
    ))
    started = perf_counter()
    with (work / 'worker.log').open('xb') as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    if status:
        raise RuntimeError(f'Isolated {entry} failed ({status}); see {work / "worker.log"}')
    opened, code = set(), set()
    with trace.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            match = SYSTEM_OPEN.search(line.rstrip())
            if not match:
                continue
            name = match.group(1)
            if name.startswith('/input/'):
                opened.add(name)
            elif name.startswith('/app/') and name.endswith('.py'):
                code.add(name.removeprefix('/app/'))
    if opened != inputs.keys() or not code:
        raise RuntimeError(f'Unexpected input access: missing={sorted(inputs.keys() - opened)}, extra={sorted(opened - inputs.keys())}')
    write(products / 'reads.json', {
        'data_read_only': {name: {'source': str(inputs[name]), 'sha256': sha(inputs[name])}
                           for name in sorted(opened)},
        'software_read_only': {name: str(source) for name, source in software.items()},
        'opened_code_sha256': {name: sha(REPO / name) for name in sorted(code)},
        'trace_sha256': sha(trace), 'seconds_in_worker': perf_counter() - started,
        'sandbox': 'bubblewrap, unshared namespaces, explicit file binds and audited successful opens',
    })
    for name in ('open.trace', 'worker.log'):
        (work / name).rename(products / name)
    products.rename(out)
    work.rmdir()
    if public:
        out.chmod(0o750)
    return out
