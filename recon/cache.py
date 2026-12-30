# SPDX-License-Identifier: Apache-2.0
"""Stage receipts, immutable run views and restartable attempts."""
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory, mkdtemp
from uuid import uuid4

from .io.common import digest, dump, load_json, load_manifest


_CONFIG = {
    'prepare': ('manifest', 'video', 'delivery', 'exclude_frames', 'cameras', 'body_poses', 'body_from_camera',
                'time_offset_ms', 'selection', 'keyframes', 'split', 'extract'),
    'pose': ('pose', 'sfm'),
    'depth': ('depth',),
    'fuse': ('depth', 'fusion'),
    'train': ('protocol', 'depth', 'train', 'threads', 'normalization', 'normalization_file', 'normalization_cast_first'),
    'eval': ('protocol', 'eval', 'train', 'threads', 'normalization', 'normalization_file', 'normalization_cast_first'),
    'export': ('protocol', 'export', 'train', 'normalization', 'normalization_file', 'normalization_cast_first'),
}

# The stage entry functions, IO, config and transforms are shared. Include every
# file under each active backend package, including new modules, but not tools
# (e.g. reel or sim) that the reconstruction stages do not import.
_SHARED = ('pipeline.py', 'cache.py', 'config.py', 'geometry', 'io/common.py')
_CODE = {
    'prepare': ('io/delivery.py', 'keyframes', 'input_contract.py', 'video/stages.py',
                'video/extract_frames.py'),
    'pose': ('poses', 'video/stages.py', 'video/sfm.py'),
    'depth': ('depth',),
    'fuse': ('depth/cache.py', 'fusion',),
    'train': ('gaussian', 'video/stages.py', 'video/normalization.py'),
    'eval': ('evaluation', 'gaussian', 'video/stages.py', 'video/normalization.py', 'video/evaluation.py'),
    'export': ('io', 'video/stages.py', 'video/normalization.py'),
}
_DISTS = {
    'prepare': ('opencv-python', 'opencv-python-headless', 'Pillow', 'av'),
    'pose': ('opencv-python', 'opencv-python-headless', 'pycolmap'),
    'depth': ('torch', 'torchvision', 'xformers', 'flash-attn', 'opencv-python', 'opencv-python-headless'),
    'fuse': ('opencv-python', 'opencv-python-headless'),
    'train': ('opencv-python', 'opencv-python-headless', 'torch', 'gsplat', 'fused-ssim'),
    'eval': ('opencv-python', 'opencv-python-headless', 'torch', 'torchvision', 'gsplat', 'torchmetrics', 'fused-ssim'),
    'export': ('torch',),
}
_REQUIRED = {
    'prepare': ('inputs.npz', 'manifest.json', 'selection.json', 'subsets.json'),
    'pose': ('cameras.npz', 'report.json'),
    'depth': ('source.json',),
    'fuse': ('initial.npz', 'report.json', 'cache/depth_m.npy', 'cache/good.npy', 'cache/frames.npz'),
    'train': ('final.pt',),
    'eval': ('metrics.json',),
    'export': ('scene.json', 'cloud.ply', 'cameras.npz'),
}


def keyed(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path, value):
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        dump(temporary, value)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _tree_files(root, *, external=False):
    suffixes = {'.py', '.so', '.yaml', '.yml', '.json'} if external else {'.py'}
    return (p for p in root.rglob('*') if p.suffix in suffixes and
            all(not part.startswith('.') and part not in ('__pycache__', 'tests')
                for part in p.relative_to(root).parts))


def _source_files(stage, cfg):
    from recon_core import __file__ as core_file
    base = Path(__file__).parent
    inputs = {}
    for entry in _SHARED + _CODE[stage]:
        path = base / entry
        for p in (_tree_files(path) if path.is_dir() else [path]):
            inputs[f'recon/{p.relative_to(base)}'] = p
    if cfg.get('protocol') == 'phone' and stage in ('train', 'eval', 'export'):
        inputs['recon/video/pipeline.py'] = base/'video/pipeline.py'
    core = Path(core_file).parent
    core_files = {'prepare': ('__init__.py', 'io.py'), 'fuse': ('fusion.py', 'revisit.py', 'scale.py'), 'export': ('ply.py',)}
    inputs.update({f'recon_core/{name}': core / name for name in core_files.get(stage, ())})
    if stage == 'depth' and not cfg.get('depth', {}).get('cache') and cfg.get('depth', {}).get('backend') != 'registered':
        root = Path(cfg.get('depth', {}).get('omega_source', base.parent/'third_party/vggt-omega'))
        if not (root / 'reconstruct_omega.py').is_file():
            raise FileNotFoundError(f'depth.omega_source needs reconstruct_omega.py in {root}; configure the Omega checkout')
        inputs.update({f'omega/{p.relative_to(root)}': p for p in _tree_files(root, external=True)})
    if stage in ('train', 'eval'):
        if spec := util.find_spec('gsplat'):
            for name in spec.submodule_search_locations or []:
                location = Path(name)
                inputs.update({f'gsplat/{p.relative_to(location)}': p for p in _tree_files(location, external=True)})
        custom_extensions = os.environ.get('TORCH_EXTENSIONS_DIR')
        if custom_extensions and Path(custom_extensions).is_dir():
            inputs.update({f'gsplat_extension/{p}': p for p in Path(custom_extensions).glob('**/gsplat_cuda*.so')})
    if stage == 'pose' and cfg.get('pose', {}).get('refine') == 'ba':
        source = cfg.get('pose', {}).get('xfeat_source')
        if source:
            roots = [Path(source)]
        else:
            spec = util.find_spec('modules')
            roots = [Path(p) for p in spec.submodule_search_locations or []] if spec else []
        inputs.update({f'xfeat/{p}': p for root in roots for p in _tree_files(root, external=True)})
    return inputs


def _metric_weights():
    """Find installed AlexNet/LPIPS assets without loading the CUDA stack."""
    hub = getattr(sys.modules.get('torch'), 'hub', None)
    if hub is not None:
        where = Path(hub.get_dir())
    else:
        cache = Path(os.environ.get('XDG_CACHE_HOME', '~/.cache')).expanduser()
        where = Path(os.environ.get('TORCH_HOME', cache/'torch')).expanduser() / 'hub'
    yield from (where / 'checkpoints').glob('alexnet-*.pth')
    if spec := util.find_spec('torchmetrics'):
        for name in spec.submodule_search_locations or []:
            linear = Path(name) / 'functional/image/lpips_models/alex.pth'
            if linear.is_file():
                yield linear


def _file_inputs(stage, cfg, root):
    if stage in ('fuse', 'eval') and cfg.get('depth', {}).get('cache'):
        if stage == 'fuse' or (cfg.get('protocol') == 'phone' and not cfg.get('eval', {}).get('omega_dir')):
            from .depth.cache import prediction_files
            yield from prediction_files(Path(cfg['depth']['cache']))
    if stage == 'eval':
        yield from _metric_weights()
    if stage == 'prepare':
        paths = [Path(cfg[k]) for k in ('manifest', 'video', 'cameras', 'body_poses', 'selection') if cfg.get(k)]
        yield from paths
        if cfg.get('delivery'):
            from .io.delivery import files
            yield Path(cfg['delivery'])/'manifest.json'
            yield from files(cfg['delivery'])
        if cfg.get('manifest'):
            excluded = set(cfg.get('exclude_frames', ()))
            manifest = load_manifest(cfg['manifest'])
            if 'schema_version' in manifest:
                from .input_contract import adapt_manifest
                manifest = adapt_manifest(manifest, cfg['manifest'], cfg)
            yield from (Path(row['path']) for row in manifest['frames'] if row.get('frame_id') not in excluded)
    elif stage == 'pose' and cfg.get('pose', {}).get('refine') == 'ba':
        if not cfg['pose'].get('xfeat_weights'):
            raise ValueError('Set pose.xfeat_weights for prior BA or disable pose.refine')
        yield Path(cfg['pose']['xfeat_weights'])
    elif stage == 'depth':
        depth = cfg.get('depth', {})
        if depth.get('backend') == 'registered':
            from .io.common import stage_manifest
            manifest = stage_manifest(root)
            selection = load_json(root/'prepare/selection.json')
            for index in selection['train_indices']:
                row = manifest['frames'][index]
                if 'depth_path' not in row:
                    raise ValueError(f'Frame {row["frame_id"]} training depth_path is missing')
                yield Path(row['depth_path'])
                if row.get('mask_path'):
                    yield Path(row['mask_path'])
        elif depth.get('cache'):
            from .depth.cache import prediction_files
            yield from prediction_files(Path(depth['cache']))
        elif depth.get('weights'):
            yield Path(depth['weights'])
        else:
            raise ValueError('Set depth.weights for Omega inference, depth.cache for window replay, or depth.backend: registered for RGB-D.')
    elif stage in ('fuse', 'train', 'eval', 'export'):
        cfg_path = cfg.get('normalization_file')
        if cfg_path and stage != 'fuse' and not (stage == 'export' and cfg.get('export', {}).get('representation') == 'point_cloud'):
            yield Path(cfg_path)
        omega = cfg.get('eval', {}).get('omega_dir')
        if stage == 'eval' and cfg.get('protocol') == 'phone' and omega:
            yield from (Path(omega) / name for name in ('depth.npy', 'conf.npy', 'frame_ids.npy'))


def _configuration(stage, cfg):
    res = {name: cfg[name] for name in _CONFIG[stage] if name in cfg}
    if stage == 'export' and cfg.get('export', {}).get('representation') == 'point_cloud':
        res = {'export': cfg['export']}
    # These products contain absolute paths to generated frames or a checkpoint.
    # Never let a copy of the run under a new root dereference the original tree.
    if ((stage == 'prepare' and cfg.get('video')) or
            (stage == 'pose' and cfg.get('pose', {}).get('provider') != 'external') or
            (stage == 'export' and cfg.get('export', {}).get('representation') != 'point_cloud')):
        res['artifact_root'] = str(Path(cfg['output']).expanduser().resolve())
    return res


def _identity(stage, cfg, root, parents, source_files, verified):
    versions = {'python': platform.python_version(), 'machine': platform.machine()}
    packages = _DISTS[stage]
    cpu_depth = stage == 'depth' and (cfg.get('depth', {}).get('cache') or
                                     cfg.get('depth', {}).get('backend') == 'registered')
    if stage == 'pose' and cfg.get('pose', {}).get('refine') == 'ba':
        packages += ('torch',)
    if cpu_depth:
        packages = ('opencv-python', 'opencv-python-headless')
    if stage == 'export' and cfg.get('export', {}).get('representation') == 'point_cloud':
        packages = ()
    for name in ('numpy', 'scipy') + packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    process_vars = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
    if 'torch' in packages:
        process_vars += ('CUDA_VISIBLE_DEVICES', 'TORCH_EXTENSIONS_DIR', 'TORCH_CUDA_ARCH_LIST')
    if stage == 'eval':
        process_vars += ('TORCH_HOME', 'XDG_CACHE_HOME')
    versions['process'] = {name: os.environ.get(name) for name in process_vars}
    binaries = ('ffmpeg', 'ffprobe') if stage == 'prepare' and cfg.get('video') else ()
    # Record the actual executable bytes where subprocess backends consume them.
    tools = {name: shutil.which(name) for name in binaries}
    try:
        # Record the manifest before resuming the iterator that reads it to
        # discover frame paths. Observe every file before its first digest.
        paths = set()
        for path in _file_inputs(stage, cfg, root):
            verified.remember([path])
            paths.add(path)
        verified.remember(source_files.values())
        verified.remember(Path(path) for path in tools.values() if path)
        inputs = {str(path.absolute()): digest(path) for path in sorted(paths)}
        code = {name: digest(path) for name, path in sorted(source_files.items())}
        binary_inputs = {name: (path, digest(path)) if path else None for name, path in tools.items()}
    except FileNotFoundError as exc:
        raise FileNotFoundError(f'{stage} input missing: {exc.filename}; check the config or restore the source file') from exc
    verified.check(stage)
    return dict(stage=stage, config=_configuration(stage, cfg), inputs=inputs, code=code, tools=binary_inputs,
                environment=versions, dependency_revision=cfg.get('dependency_revision'), parents=parents)


def _outputs(path, verified):
    files = [p for p in sorted(path.rglob('*')) if p.is_file() and p != path/'complete.json']
    verified.remember(files)
    return {p.relative_to(path).as_posix(): digest(p) for p in files}


def _record(path, stage, key, verified):
    try:
        verified.remember([path/'complete.json'])
        rec = load_json(path/'complete.json')
        expected = rec['outputs']
        if (rec['schema_version'] != 2 or rec['stage'] != stage or rec['fingerprint'] != key or
                keyed(rec['identity']) != key or not expected or
                not set(_REQUIRED[stage]).issubset(expected) or _outputs(path, verified) != expected):
            raise ValueError('receipt, contents or file inventory differ')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f'Cached {stage} artifact changed at {path}; inspect it or run --through {stage} --repair') from exc
    return rec


@contextmanager
def _locked(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.recon.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class _VerifiedFiles:
    """Detect concurrent changes between stages without rehashing large parents each time."""

    def __init__(self):
        self.stamps = {}

    @staticmethod
    def _stamp(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def remember(self, paths):
        for path in paths:
            if path not in self.stamps:
                self.stamps[path] = self._stamp(path)

    def check(self, stage):
        for path, old in self.stamps.items():
            try:
                if self._stamp(path) == old:
                    continue
            except OSError as exc:
                raise RuntimeError(f'{stage} inputs changed or became inaccessible at {path}; '
                                   'restore stable inputs before retrying') from exc
            raise RuntimeError(f'{stage} inputs changed at {path}; restore stable inputs before retrying')


def _run_stage(stage, function, cfg, root, output, parents, allow_compute, repair, verified):
    source = _source_files(stage, cfg)
    identity = _identity(stage, cfg, root, parents, source, verified)
    key = keyed(identity)
    storage = output/'.stages'/stage/key
    pointer = storage/'current.json'
    if pointer.exists():
        try:
            attempt = load_json(pointer)['attempt']
            if not isinstance(attempt, str) or len(attempt) != 32 or any(c not in '0123456789abcdef' for c in attempt):
                raise ValueError('invalid attempt identifier')
            path = storage/attempt/'result'
            # A rejected attempt must not become a dependency of its repair.
            cached = _VerifiedFiles()
            record = _record(path, stage, key, cached)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            if not repair or not allow_compute:
                raise RuntimeError(f'Cached {stage} artifact changed at {storage}; inspect it or run --through {stage} --repair') from exc
        else:
            verified.stamps.update(cached.stamps)
            verified.check(stage)
            print(f'{stage}: cached', flush=True)
            return path, record
    if not allow_compute:
        raise RuntimeError(f'Run prerequisite stage {stage} first (re-run through {stage} if inputs or backends changed)')
    storage.mkdir(parents=True, exist_ok=True)
    attempt = uuid4().hex
    parent = storage/attempt
    path = parent/'result'
    path.mkdir(parents=True)
    dump(parent/'identity.json', identity)
    print(f'{stage}: running ({attempt})', flush=True)
    try:
        function(cfg, path, root)
        outputs = _outputs(path, verified)
        if not outputs or not set(_REQUIRED[stage]).issubset(outputs):
            raise RuntimeError(f'{stage} did not produce its required outputs at {path}')
        if _identity(stage, cfg, root, parents, _source_files(stage, cfg), verified) != identity:
            raise RuntimeError(f'{stage} inputs changed during execution; restore stable inputs before retrying')
        rec = dict(schema_version=2, stage=stage, fingerprint=key, identity=identity, outputs=outputs)
        _atomic_json(path/'complete.json', rec)
        verified.remember([path/'complete.json'])
        _atomic_json(pointer, dict(attempt=attempt))
    except (Exception, KeyboardInterrupt) as exc:
        dump(parent/'failure.json', dict(error=type(exc).__name__, message=str(exc), stage=stage))
        if isinstance(exc, ImportError):
            raise RuntimeError(f'{stage} optional dependency unavailable: {exc}; install the configured backend dependencies') from exc
        raise
    return path, rec


def _valid_view(path, document):
    try:
        if path.is_symlink() or load_json(path/'run.json') != document:
            return False
        expected = {'run.json', *document['artifacts']}
        if {entry.name for entry in path.iterdir()} != expected:
            return False
        for name, target in document['artifacts'].items():
            link = path/name
            if not link.is_symlink() or os.readlink(link) != str(Path('..')/target) or not link.is_dir():
                return False
        return True
    except (OSError, ValueError):
        return False


def _publish_view(output, stages, results, parents, repair):
    key = keyed(results)
    result = output/key
    document = dict(schema_version=2, stage=stages[-1], stages=parents, artifacts=results)
    if result.exists() or result.is_symlink():
        if _valid_view(result, document):
            return result
        if not repair:
            raise RuntimeError(f'Published run view changed at {result}; inspect it or rerun with --repair')
        result.rename(output/f'.recon-invalid-{key}-{uuid4().hex}')
    # Publish an entire view together. Each symlink targets an immutable attempt.
    payload = Path(mkdtemp(prefix='.recon-publish-', dir=output))
    try:
        for stage, relative in results.items():
            (payload/stage).symlink_to(Path('..')/relative, target_is_directory=True)
        dump(payload/'run.json', document)
        payload.rename(result)
    finally:
        if payload.exists():
            shutil.rmtree(payload)
    return result


def run_stages(cfg, stages, functions, only, repair):
    output = Path(cfg['output']).expanduser().resolve()
    with _locked(output), TemporaryDirectory(prefix='.recon-run-', dir=output) as temporary:
        root = Path(temporary)
        results, parents = {}, {}
        verified = _VerifiedFiles()
        for stage in stages:
            path, record = _run_stage(stage, functions[stage], cfg, root, output, dict(parents),
                                      not only or stage == only, repair, verified)
            relative = path.relative_to(output)
            (root/stage).symlink_to(Path('..')/relative, target_is_directory=True)
            results[stage] = relative.as_posix()
            parents[stage] = dict(fingerprint=record['fingerprint'], outputs=keyed(record['outputs']))
        verified.check(stages[-1])
        result = _publish_view(output, stages, results, parents, repair)
        _atomic_json(output/'latest.json', dict(root=str(result), fingerprint=result.name, stage=stages[-1]))
        return result
