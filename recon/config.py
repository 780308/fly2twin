"""Configuration boundary for the staged reconstruction pipeline."""
from pathlib import Path
import math

import yaml


class _ConfigLoader(yaml.SafeLoader):
    """Refuse a second value for the same field before YAML loses the first."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            # Preserve valid YAML merge keys and their documented precedence.
            if key.tag == 'tag:yaml.org,2002:merge':
                continue
            field = self.construct_object(key, deep=deep)
            if not isinstance(field, str):
                raise ValueError(f'Configuration field name must be text at line {key.start_mark.line+1}')
            if field in seen:
                raise ValueError(f'Duplicate YAML key {field} at line {key.start_mark.line+1}')
            seen.add(field)
        return super().construct_mapping(node, deep=deep)


def _keys(*names, **sections):
    return dict(dict.fromkeys(names), **sections)


# Every key the pipeline reads; INPUTS.md documents each one. A misspelt key would otherwise
# switch its feature off silently and still give the run a new fingerprint directory.
# None marks a value, a mapping marks a section with its own allowed keys.
KEYS = _keys(
    'manifest', 'video', 'delivery', 'output', 'exclude_frames', 'protocol', 'cameras',
    'body_poses', 'body_from_camera', 'time_offset_ms', 'selection', 'normalization_file',
    'normalization_cast_first', 'threads', 'dependency_revision', 'schema_version',
    normalization=_keys('normalization_center', 'meters_per_unit', 'scene_scale'),
    extract=_keys('target_frames', 'min_frames', 'long_edge', 'scan_width', 'quality', 'hdr',
                  'train_subset', 'sfm_multiple'),
    sfm=_keys('camera_model', 'focal_factor', 'overlap', 'loop_keyframes', 'loop_max_pairs',
              'loop_min_gap', 'max_features', 'peak_threshold', 'min_model_size', 'threads'),
    pose=_keys('provider', 'refine', 'units', 'scale_source', 'position_sigma_m', 'xfeat_source', 'xfeat_weights',
               'batch_size', 'ransac_threads',
               metric=_keys('camera_height_m')),
    keyframes=_keys('enabled', 'translation_m', 'rotation_deg', 'max_gap_s', 'trim_static'),
    split=_keys('mode', 'exclude_blur'),
    depth=_keys('weights', 'cache', 'omega_source', 'resolution', 'first_window', 'new_frames',
                'overlap', 'backend', 'min_valid_fraction'),
    fusion=_keys('max_points', 'revisit', 'ignore_missing_support'),
    train=_keys('seed', 'resolution', 'steps', 'exact_steps', 'scale_densification',
                'schedule_rounding', 'sh_interval', 'reset_at_zero', 'discard_initial_permutation',
                'depth_lambda', 'aniso_lambda', 'pose_opt', 'pose_lr', 'pose_reg', 'max_width',
                'image_cache_frames'),
    eval=_keys('alignment_steps', 'aligned_width', 'omega_dir'),
    export=_keys('reference_drone', 'name', 'subtitle', 'representation', 'require_metric'),
)


def unknown_keys(cfg, allowed=KEYS, prefix=''):
    errors = []
    where = prefix[:-1] or 'the top level'
    experimental = ('ignore_missing_support',) if where == 'fusion' else ()
    standard = ', '.join(key for key in allowed if key not in experimental)
    description = f'({where} allows {standard})'
    if experimental:
        description += f'; optional experimental fields: {", ".join(experimental)}'
    for key, value in cfg.items():
        if key not in allowed:
            errors.append(f'unknown key {prefix}{key} {description}')
        elif allowed[key] is not None:
            if isinstance(value, dict):
                errors += unknown_keys(value, allowed[key], f'{prefix}{key}.')
            else:
                errors.append(f'{prefix}{key} must be a mapping')
    return errors


def validate(cfg):
    if not isinstance(cfg, dict):
        raise ValueError('Reconstruction configuration must be a YAML mapping')
    errors = unknown_keys(cfg)
    if errors:
        raise ValueError('Invalid reconstruction configuration: ' + '; '.join(errors))
    pose = cfg.get('pose', {})
    if sum(bool(cfg.get(k)) for k in ('manifest', 'video', 'delivery')) != 1:
        errors.append('provide exactly one of manifest, video or delivery')
    if cfg.get('delivery') and (cfg.get('cameras') or cfg.get('body_poses')):
        errors.append('delivery provides metric poses; use a manifest to supply a separate camera source')
    if not cfg.get('output'):
        errors.append('output is required')
    if cfg.get('protocol', 'drone') not in ('drone', 'phone'):
        errors.append('protocol must be drone or phone')
    provider = pose.get('provider', 'external' if cfg.get('cameras') or cfg.get('body_poses') else 'colmap')
    if provider not in ('external', 'glomap', 'colmap'):
        errors.append('pose.provider must be external, glomap or colmap')
    if pose.get('refine', 'none') not in ('none', 'ba'):
        errors.append('pose.refine must be none or ba')
    if 'units' in pose and (pose.get('provider', 'external') != 'external' or pose['units'] not in ('meters', 'arbitrary')):
        errors.append('pose.units is meters or arbitrary and only applies to external poses')
    if 'scale_source' in pose and (not isinstance(pose['scale_source'], str) or pose['scale_source'].strip().casefold() in ('', 'unknown')
                                   or pose.get('units') != 'meters'):
        errors.append('pose.scale_source requires a nonempty source description and explicit pose.units: meters')
    if 'threads' in cfg and (type(cfg['threads']) is not int or cfg['threads'] <= 0):
        errors.append('threads requires a positive integer')
    if 'time_offset_ms' in cfg:
        offset = cfg['time_offset_ms']
        if type(offset) not in (int, float) or not math.isfinite(offset) or not cfg.get('body_poses'):
            errors.append('time_offset_ms requires a finite clock offset and body_poses')
    if 'body_from_camera' in cfg and not cfg.get('body_poses'):
        errors.append('body_from_camera only applies to body_poses')
    if 'body_poses' in cfg and 'body_from_camera' not in cfg:
        errors.append('body_poses requires calibrated body_from_camera; supply the 4x4 T_BC transform')
    if cfg.get('split', {}).get('mode', 'holdout') not in ('holdout', 'all_clear'):
        errors.append('split.mode must be holdout or all_clear')
    height = pose.get('metric', {}).get('camera_height_m')
    if height is not None and (type(height) not in (float, int) or not math.isfinite(height) or height <= 0):
        errors.append('pose.metric.camera_height_m must be positive')
    if 'schema_version' in cfg and (type(cfg['schema_version']) is not int or cfg['schema_version'] != 1):
        errors.append('schema_version must be 1')
    path_fields = ('manifest', 'video', 'delivery', 'output', 'cameras', 'body_poses', 'selection', 'normalization_file')
    for field in path_fields:
        if field in cfg and (not isinstance(cfg[field], (str, Path)) or not str(cfg[field])):
            errors.append(f'{field} must be a nonempty path')
    excluded = cfg.get('exclude_frames', [])
    if not isinstance(excluded, (tuple, list)) or any(type(i) is not int or i < 0 for i in excluded) or len(set(excluded)) != len(excluded):
        errors.append('exclude_frames needs unique nonnegative integer frame IDs')
    if cfg.get('cameras') and cfg.get('body_poses'):
        errors.append('supply one camera source, cameras or body_poses')
    depth, export, fusion = (cfg.get(k, {}) for k in ('depth', 'export', 'fusion'))
    if depth.get('backend', 'omega') not in ('omega', 'registered'):
        errors.append('depth.backend must be omega or registered')
    if depth.get('backend') == 'registered':
        if not cfg.get('manifest') or pose.get('provider', 'external') != 'external':
            errors.append('registered depth requires an external-pose manifest')
        if cfg.get('protocol') == 'phone' or pose.get('refine', 'none') != 'none':
            errors.append('registered depth uses unrefined external poses with the drone protocol')
        invalid = set(depth) & {'weights', 'cache', 'omega_source', 'first_window', 'new_frames', 'overlap'}
        if invalid or fusion.get('revisit'):
            errors.append('registered depth does not accept learned weights, cache, window parameters or fusion.revisit')
    elif 'min_valid_fraction' in depth:
        errors.append('depth.min_valid_fraction requires depth.backend: registered')
    if fusion.get('ignore_missing_support') and depth.get('backend') != 'registered':
        errors.append('fusion.ignore_missing_support requires registered depth')
    if export.get('representation', 'gaussians') not in ('gaussians', 'point_cloud'):
        errors.append('export.representation must be gaussians or point_cloud')
    if export.get('representation') == 'point_cloud' and export.get('reference_drone'):
        errors.append('export.reference_drone applies to Gaussian export only')
    for section, fields in ((depth, ('first_window', 'new_frames', 'overlap')), (cfg.get('train', {}), ('steps', 'seed'))):
        for field in fields:
            if field in section and (type(section[field]) is not int or section[field] < (0 if field in ('overlap', 'seed') else 1)):
                errors.append(f'{field} requires an integer in range')
    for label, section in (('depth', depth), ('train', cfg.get('train', {}))):
        if 'resolution' in section:
            size = section['resolution']
            if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
                errors.append(f'{label}.resolution requires two positive integers, width then height')
    if 'max_points' in fusion and (type(fusion['max_points']) is not int or not 4 <= fusion['max_points'] <= 1_000_000):
        errors.append('fusion.max_points must be an integer between 4 and 1000000')
    fraction = depth.get('min_valid_fraction', .01)
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        errors.append('depth.min_valid_fraction must be in (0, 1]')
    for label, section, fields in (('split', cfg.get('split', {}), ('exclude_blur',)),
                                    ('keyframes', cfg.get('keyframes', {}), ('enabled', 'trim_static')),
                                    ('fusion', fusion, ('revisit', 'ignore_missing_support')),
                                    ('export', export, ('reference_drone', 'require_metric'))):
        for field in fields:
            if field in section and type(section[field]) is not bool:
                errors.append(f'{label}.{field} requires a boolean')
    if errors:
        raise ValueError('Invalid reconstruction configuration: ' + '; '.join(errors))


def load(path):
    """Load and resolve a CLI configuration relative to its own file."""
    path = Path(path).expanduser().resolve()
    try:
        cfg = yaml.load(path.read_text(), Loader=_ConfigLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid YAML configuration {path}: {exc}') from exc
    validate(cfg)
    sections = (
        (cfg, ('manifest', 'video', 'delivery', 'cameras', 'selection', 'normalization_file', 'body_poses', 'output')),
        (cfg.get('depth', {}), ('cache', 'weights', 'omega_source')),
        (cfg.get('pose', {}), ('xfeat_source', 'xfeat_weights')),
        (cfg.get('eval', {}), ('omega_dir',)),
    )
    for section, keys in sections:
        for key in keys:
            if key in section:
                if not isinstance(section[key], str) or not section[key]:
                    raise ValueError(f'{key} must be a nonempty YAML path')
                section[key] = str((path.parent / Path(section[key]).expanduser()).resolve())
    return cfg
