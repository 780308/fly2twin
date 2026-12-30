# Input and output contract

2026-12-30

## Image manifest

JSON, with arbitrary increasing integer frame IDs (filenames need not be numbered), strictly increasing nanosecond timestamps and a shared pinhole calibration. Paths are relative to the manifest, or absolute. All images use the same resolution. Supply undistorted RGB for the external pose provider; GLOMAP and COLMAP providers accept raw distorted images and write undistorted PNGs. Image-only input may omit `K`: SfM estimates a shared camera. Supplying camera/body poses without a camera archive requires `K`.

```json
{
  "resolution": [1280, 720],
  "K": [[900, 0, 640], [0, 900, 360], [0, 0, 1]],
  "frames": [
    {"frame_id": 101, "timestamp_ns": 1000000000, "path": "rgb/frame-a.png"},
    {"frame_id": 105, "timestamp_ns": 1200000000, "path": "rgb/frame-b.png"}
  ]
}
```

This two-frame fragment illustrates the schema, not a sufficient reconstruction scene. Provide a textured, overlapping sequence with translation and viewpoint diversity. Each row may alternatively include a 4×4 `c2w`. Convention: camera right/down/forward, `T_AB` maps B into A. Legacy external pose units come from `pose.units` or from the verified onboard delivery format. An external archive without a unit declaration retains scene units.

For an onboard delivery, keep the +Z-up package together. The adapter matches frame counts, IDs, available nanosecond timestamps, camera arrays, image dimensions and the declared camera-to-world convention. The adapter consumes rectified pinhole RGB. If `camera_info` is present, every frame's dimensions and K must agree with the package (absolute K tolerance 1e-8 pixels), with absent or zero distortion (absolute D tolerance 1e-10 as in onboard BA). Without CameraInfo the producer must establish rectification independently. Apply any known time offset once at capture and leave the backend offset zero. Use the package poses without overriding them with an unrelated camera archive or body track. The manifest, actual RGB files, poses and completed landing BA enter the cache identity even for a legacy empty hash table. A supplied nonempty table must cover these data files and every listed digest must match. See `prepare/delivery.json` for the pose source and number of verified package hashes. Zero means no producer hashes were available. The original JPEG grayscale decoder still supplies the blur scores.

Config paths are relative to the YAML file. Supply exactly one of `manifest`, `video` or `delivery`, plus `output`. Optional `exclude_frames` lists frame IDs dropped from the prepared manifest before splitting, written to `prepare/excluded_frames.json`; use it for frames the SfM provider cannot register (the providers otherwise reject incomplete registration). `delivery` is an onboard delivery package (`drone3d_onboard.export`): frames are its keyframes, K its shared CameraInfo, and poses the landing-BA cameras when the package records a completed onboard BA, otherwise the onboard LIO poses; use `pose.provider: external`. Optional `cameras` is a trusted NPZ with `frame_ids[N]`, `c2w[N,4,4]`, `K[N,3,3]`; exact IDs and order must match the manifest. To fit metric scale from an arbitrary-scale archive, also include `points[M,3]`; `colors[M,3]` is retained when supplied.

For `video`, prepare calls the shared phone extractor using the `extract` mapping. It scans low-resolution luma, chooses the sharpest source frame in each uniform timeline bin, then extracts selected JPEGs with the configured HDR handling. Manifest `frame_id` is the source frame number, `timestamp_ns = round(time_s × 1e9)` from the extraction record, and `path` points to that frame. The phone preset uses 400 target bins × SfM multiple 3, `train_subset: all`, minimum 200 × 3, long edge 1920, scan width 640, JPEG quality 2, HDR auto: 1200 selected frames on the reference video.

## Configuration reference

The table lists every accepted key; `recon/config.py` holds the same list (`KEYS`). Any other top-level or section key is an error that names the key and the keys its section allows, so a misspelt `fusion.revisit` stops the run instead of silently running without it.

| Key | Default / meaning |
| --- | --- |
| `manifest`, `video` or `delivery`, `output` | Exactly one input source and the output parent directory |
| `schema_version` | Optional configuration schema version `1`. A version 1 frame manifest declares its own schema separately |
| `exclude_frames` | Optional frame IDs dropped from the prepared manifest before splitting; see above |
| `protocol` | `drone` (default) or `phone`; train/eval loading and scoring protocol |
| `extract.target_frames` | 300; uniform timeline bins, one sharpest frame each |
| `extract.min_frames` | 200; lower bound on selected frames |
| `extract.sfm_multiple` | 3; extract this many times more frames for SfM (1 disables the dense SfM set) |
| `extract.train_subset` | `all`: train on every extracted frame; `subset`: every `sfm_multiple`-th |
| `extract.long_edge` | 1600; long side of extracted JPEGs, px |
| `extract.scan_width` | 640; width of the low-resolution sharpness scan |
| `extract.quality` | 2; ffmpeg JPEG `-q:v` |
| `extract.hdr` | `auto`, `on` or `off`; HDR tone mapping on extraction |
| `sfm.camera_model` | `SIMPLE_RADIAL`; shared COLMAP camera model for GLOMAP |
| `sfm.focal_factor` | 1.2; initial focal = factor × max(width, height), refined by BA |
| `sfm.overlap` | 20; sequential matching overlap |
| `sfm.loop_keyframes`, `sfm.loop_max_pairs`, `sfm.loop_min_gap` | 60, 600, 0 (= 2 × overlap); loop-closure keyframes (0 disables), pair cap and minimum index distance |
| `sfm.max_features` | 8192; SIFT features per frame |
| `sfm.peak_threshold` | 0 keeps the COLMAP default |
| `sfm.min_model_size` | 10; smallest model GLOMAP keeps |
| `sfm.threads` | 8; COLMAP feature, matching and mapping threads |
| `cameras` | Optional external camera NPZ; sparse points are needed for camera-height scale fitting |
| `body_poses`, `body_from_camera`, `time_offset_ms` | Optional body trajectory, 4×4 extrinsic and RGB query offset; default offset 0 ms |
| `pose.provider` | `external`, `glomap` or `colmap`; inferred as external with supplied poses, otherwise colmap |
| `pose.refine` | `none` (default) or `ba`; optional position-prior BA after provider and metric conversion |
| `pose.units`, `pose.scale_source` | `meters` or `arbitrary` for external poses. Unlabelled legacy input stays in scene units. Supply `pose.scale_source` for the origin of an external metric scale |
| `pose.metric.camera_height_m` | Optional assumed median camera height to scale arbitrary provider output |
| `pose.position_sigma_m` | 0.05; Cartesian position prior standard deviation |
| `pose.xfeat_source` | Optional XFeat checkout, relative to the YAML file; added to the import path before `modules.xfeat` is imported, an error if it has no `modules/xfeat.py`. Without it XFeat must already be importable (`PYTHONPATH`) |
| `pose.xfeat_weights`, `pose.batch_size`, `pose.ransac_threads` | Explicit user-owned checkpoint; matching batch size 8; fundamental-matrix RANSAC on a 4-thread pool while the next batch matches (OpenCV 4.x FM_RANSAC seeds itself per call, so output is bit-identical to one thread; 2026-11-03, 1,500 image pairs on GPU: 134 s → 41 s, all saved arrays identical) |
| `keyframes.enabled` | False for already-selected images; enable only on candidate sequences |
| `keyframes.translation_m`, `rotation_deg`, `max_gap_s`, `trim_static` | 0.15, 8, 2, true |
| `selection` | Optional exact split JSON; otherwise every eighth selected frame is test |
| `split.mode`, `split.exclude_blur` | `holdout`, true; phone uses false so all non-test frames train |
| `normalization`, `normalization_file` | Optional fixed three-field normalization (`normalization_center`, `meters_per_unit`, `scene_scale`); file takes precedence |
| `normalization_cast_first` | false; drone protocol casts c2w to float32 before subtracting the normalization centre, as the reference drone run did; reproduces that run's training coordinates exactly |
| `depth.backend` | `omega` by default, or `registered` with a version 1 calibrated RGB-D manifest |
| `depth.weights`, `depth.cache` | Explicit Omega weights, or a precomputed window folder. The cache bypasses inference |
| `depth.min_valid_fraction` | Registered depth only. Minimum per-training-frame fraction of positive valid depth on the fusion grid, default `0.01` |
| `depth.omega_source` | Repository `third_party/vggt-omega`, located relative to the installed recon package; explicit paths are relative to the YAML file |
| `depth.resolution` | Width and height. Omega defaults to [512,288] and uses the width as inference long edge. Its actual output must match both values. Registered depth defaults to RGB resolution and regrids with nearest-neighbour sampling |
| `depth.first_window`, `depth.new_frames`, `depth.overlap` | 40, 30, 10; V1.0 window planning below |
| `fusion.max_points` | 300000; permitted range 4..1000000 |
| `fusion.revisit` | false; true corrects every training frame's depth scale with surfaces that other windows also saw ([recon_core](../../recon_core/README.md), `revisit.py`) before fusing. The cached metric depth and `scales.npz` then include the correction, `scales.npz` gains `revisit_log_scale` and `report.json` a `revisit` summary. Absent or false reproduces earlier outputs exactly |
| `fusion.ignore_missing_support` | Registered depth only, default false. Count neighbours with valid measured depth toward the existing support quota. At least one supporting view remains required |
| `train.seed`, `train.resolution` | 42, [640,360] |
| `train.steps` | Optional; default max(30000, nearest-1000(frame_count×60)), or frame_count×60 with `exact_steps` |
| `train.exact_steps` | false; true makes the default step count exactly 60 visits per training frame instead of at least 30000 |
| `train.scale_densification` | true; densification start/stop/reset/refine steps scale with steps/30000 |
| `train.schedule_rounding` | `truncate`; `round` rounds the scaled densification steps instead |
| `train.sh_interval` | steps/30; steps between spherical-harmonic degree increases |
| `train.reset_at_zero` | false; true also resets opacity at step 0, as the phone reference did |
| `train.discard_initial_permutation` | false; true draws and discards one frame permutation before training, as the phone reference did |
| `train.max_width`, `train.image_cache_frames` | 1600, 32; phone protocol only: training image width and decoded-frame cache size |
| `train.depth_lambda`, `train.aniso_lambda` | 0.1, 0.1; the reference drone run's values |
| `train.pose_opt` | false; per training camera a right-composed SE(3) residual (translation + continuous 6D rotation), identity at start; test cameras are not optimised |
| `train.pose_lr`, `train.pose_reg` | 1e-5, 1e-6; Adam learning rate (no decay) and weight of the squared 9-value residual of the current camera; translation in normalised scene units |
| `eval.alignment_steps` | 200; use 200 for comparison with the reported protocol |
| `eval.aligned_width` | 960; phone protocol only: image width of the colour+pose fitted evaluation |
| `threads` | 4 for training/evaluation CPU image operations |
| `eval.omega_dir` | Optional phone-only historical `depth.npy`, `conf.npy`, `frame_ids.npy` prior; otherwise read raw depth-window new owners |
| `dependency_revision` | Optional revision label used by every stage. Change it when an external runtime dependency outside the receipt changes |
| `export.reference_drone` | false; true reproduces the reference drone run's export: unit quaternions in `gaussians.ply`, and `preview.splat` colour and opacity truncated rather than rounded |
| `export.name`, `export.subtitle` | Optional scene title and subtitle in `scene.json` |
| `export.representation` | `gaussians` (default) or `point_cloud`. Point-cloud runs end after fusion and export without training and rendering evaluation |
| `export.require_metric` | Default false. Either export requires metric units backed by recorded provenance or a recorded scale assumption when this is true |

With `train.pose_opt`, training also writes `optimized_poses.npz` (training `frame_ids` and world `c2w`, metric input stays metric) and stores the residuals with their frame IDs under `pose` in `final.pt`; when off, nothing is created and `pose` stays `None`.

Pose optimisation does not replace landing BA (office_gs_04, 2935 training / 433 interpolation test frames, 30000 steps, BA test cameras; PSNR fixed → after the 200-step test pose fit): BA cameras 23.82 → 24.51 dB; LIO cameras 21.34 → 22.96; LIO + pose_opt at lr 1e-5 / reg 1e-6 21.48 → 24.13, i.e. it recovers about three quarters of the fitted-pose gap but stays 0.38 dB below BA; at lr 1e-4 / reg 1e-4 both LIO (18.75 → 21.79) and BA (18.74 → 21.88) cameras degrade badly. The LIO arms reused the BA-pose fused initial cloud and depth cache, which favours them. The optimised LIO rotations moved 0.17° median and stayed 0.64° from BA (0.72° before), so the residual mostly absorbs inconsistencies rather than recovering the BA cameras.

YAML values under `pose`, `depth`, `train`, etc. are nested mappings. No model checkpoint, GPU lock, toolchain path or local dataset is defined in package source. Published example paths are placeholders and must be replaced; examples do not claim to contain a redistributable dataset.

Blur is evaluated on the candidate sequence **before** motion keyframe thinning, then indexed by selected frames. A frozen split never changes based on this diagnostic blur calculation. Prefer uniformly sampled candidate timestamps so a radius of 10 candidates has a predictable temporal extent.

## Pose provider, metric conversion and refinement

The stage order is **provider → metric scale (when arbitrary) → optional prior BA**. `external` imports the camera archive, manifest c2w or interpolated body poses. `glomap` runs global SfM through the shared phone implementation and `sfm` mapping, exporting sparse points/colors and undistorted PNGs with the undistorted `new_K`. `colmap` retains the incremental shared-OPENCV implementation. Both SfM providers output arbitrary scale, update `pose/manifest.json`, and reject incomplete registration rather than silently dropping split frames.

`pose.refine: ba` uses the provider output as Cartesian position priors (default σ = 0.05 m), with the existing SIFT/XFeat and prior-BA path, after any metric conversion. Provider-internal BA does not disable this independent refinement slot. GLOMAP+outer-BA and COLMAP+outer-BA wiring is covered with mocked CPU inputs; **real-scene refinement for these combinations is unverified**. For arbitrary-scale providers, supply the metric camera height before interpreting the prior σ in metres. Former cached/prior/SfM configuration values are replaced by external+none / external+ba / colmap+none; the old mode key is rejected, not translated.

The phone preset's metric adapter in [metric.py](../poses/metric.py) assumes a median camera height; it does not measure it. It takes median camera centre, trajectory P95 radius `r`, and normalized median `-camera_y` as an up prior. Candidate points lie more than `0.1r` below the centre. Seed 42 samples up to 30000 candidates and performs 3000 three-point RANSAC trials: degenerate cross-product norm <1e-9 is skipped; normals must be within 25° of up, at least 95% of cameras above the plane, median camera height ≥`0.2r`; support is residual <`0.01r`. It chooses maximum support, refits the plane three times with PCA, then returns `camera_height_m / median_camera_height_sfm`. Translation and sparse points are multiplied in their original dtype. `pose/report.json` stores the complete `scale_assumption` diagnostic (plane, prior, thresholds, support, height percentiles, scale and `measured: false`); units become metres based on the assumption. No world-axis rotation is applied. Exact reproduction of the phone reference scale uses NumPy 1.26.4/OpenBLAS 0.3.23.dev with `OPENBLAS_NUM_THREADS=4`, `OMP_NUM_THREADS=4` supplied by the caller. The unchanged float32 PCA products are thread-sensitive: one thread produced scale 0.6891526456574119 versus reference 0.6891526265461935; 2/4/8/16 threads reproduced every scale diagnostic field exactly. No thread setting is forced inside the adapter.

## Body poses, calibration, timestamps

Instead of camera poses, provide `body_poses` NPZ with `timestamp_ns`, `position[N,3]`, `quaternion_xyzw[N,4]`; `body_from_camera` is the 4×4 `T_BC`. Query body poses at `RGB timestamp + time_offset_ms`. Translation uses linear interpolation, rotation uses SLERP. Out-of-range queries are flagged and pipeline preparation rejects them; no silent extrapolation.

Keep every distinct timestamp, including stops and pure rotations. A repeated timestamp is coalesced only if translation and rotation agree. Opposite quaternion signs represent the same rotation. Conflicting or decreasing timestamps and nanosecond overflows are rejected. The older motion-thinning helper remains available for its original callers. It discards dwell time, so the pipeline no longer applies it to the interpolation timeline.

The S380 example uses translation `[0.056558,-0.006717,-0.077751]` m and normalized quaternion xyzw `[-0.494176,0.506142,-0.498990,0.500618]`, with +40 ms query offset. It is a measured calibration for one assembly, not a universal default or flight-validated calibration.

## Splits and normalization

Without a frozen split, every eighth selected frame (`7::8`) is a test frame; `split.exclude_blur: true` excludes blurred frames from training but not BA. The phone preset sets it false: with 1200 frames, training indices are `index % 8 != 7` (1050 frames) and test indices are `index % 8 == 7` (150 frames). Optional `selection` JSON specifies `train_indices`, `test_indices`, `train_frame_ids` and optional `holdout_frame_ids`/`interpolation_frame_ids`. Indices refer to the prepared manifest. Frozen splits are authoritative and never reselected using newly computed blur scores. Use unique integer indices in range. The train and test sets must be disjoint. If supplied, each ID vector must agree with its index vector in order. The optional holdout and interpolation groups must be disjoint and their union must equal the test set.

For the drone protocol, optional `normalization` mapping or `normalization_file` JSON provides `normalization_center[3]`, `meters_per_unit` and `scene_scale`. New scenes default to mean training-camera center, maximum training radius, and 1.1 times the maximum normalized camera distance from the all-camera mean. Training coordinate is `(world-center)/meters_per_unit`; export inverts it. Reproduction may freeze these three fields rather than recompute them after BA.

## Phone preset training and evaluation

[phone_video.yaml](../../configs/phone_video.yaml) applies the drone method to phone video; it is not the historical RGB-only experiment: GLOMAP + assumed camera height 1.4 m, 512×288 Omega, 40/30/10 windows, unchanged drone fusion with a 1000000-point cap, then the shared trainer with inverse-depth Pearson loss λ=0.1 and anisotropy λ=0.1. Training uses seed 42, exact N×60 steps, scaled densification with round scheduling, initial permutation discarded, and reset at zero, matching the formal phone reference run.

`protocol: phone` uses the shared phone normalization: median training centre, radius guarded by `max(median+8*MAD,1.5*median)` (zero MAD replaced by half the median), P95 radius over retained centres; drop guarded outliers and registered cameras beyond five P95 radii. c2w is cast to float32 before normalization; K is scaled proportionally (no pixel-centre offset). The frame cache is bounded by `train.image_cache_frames` (preset 1200); `train.max_width` is 1600. Initialization comes from `fuse/initial.npz`, never the sparse cloud, and depth loss reads `fuse/cache`. Phone train writes its normalization sidecar. Phone export inverts this same normalization.

Phone eval uses the shared phone evaluator: fixed-pose full-frame 1600-wide RGB scores; 960-wide per-test-frame colour+SE3 alignment (200 Adam steps, learning rate 1e-4); and floater fraction with confidence percentile 50 and threshold 0.7 times linearly aligned prior depth. Default prior reads each `windows.json` new-owner raw depth/confidence, including test frames. Optional `eval.omega_dir` instead reads historical depth/conf/frame_ids arrays. The formal phone reference run's prior had an additional intrinsic ray remap and sparse-track scale; the new default is **not claimed numerically equivalent to that historical floater result**. Neither source uses the train-only zero-filled fusion test slots.

The historical formal phone reference result was 32.616 dB fixed-pose PSNR at 1600 width and 1848645 Gaussians. Those are reference measurements, not a GPU rerun of these staged changes. `--only train` and `--only eval` input wiring is tested on synthetic CPU data with GPU training/evaluation mocked; staged GPU quality remains to be verified. Historical RGB-only phone training settings were kept in the equivalence runner `scripts/equivalence.py` (deleted; recover it from commit ea029bb), not in the phone preset.

### Phone preset staged CPU acceptance (2026-10-29)

With the cached GLOMAP cameras/undistorted images of the end-to-end video reproduction, the reference phone window predictions converted float16→float32, assumed height 1.4 m and the four-thread BLAS environment above, `recon run --through fuse` reproduced these reference artifacts bit for bit. Bitwise equality means same dtype/shape/array bytes, with zero tolerance; cloud rows were lexicographically sorted by XYZ before comparing points and associated colours.

| Compared artifact | Size / value | Result |
| --- | --- | --- |
| Metric scale and complete plane diagnostic | 0.6891526265461935 SfM units→assumed m; `measured=false` | Exact |
| c2w / sparse points | 1200 cameras / 466154 points | Bitwise identical |
| Train / test indices | 1050 / 150 | Bitwise identical |
| Window / frame scales | 40 / 1050 | Bitwise identical |
| depth_m / good | 1200×288×512, float32 / bool | Bitwise identical |
| Sorted initialization points / colours | 934231×3 each, float32 | Bitwise identical |
| points_at_2cm / points / voxel_m | 934231 / 934231 / 0.02 m | Exact |

Real-video prepare decoded 2590 frames and selected 1200; extracted source IDs and manifest IDs exactly matched the end-to-end video reproduction, and timestamps exactly matched `round(extract.time_s × 1e9)`. The staged phone loader also exactly matched the formal phone reference loader's normalized c2w/K, train/test/registered indices, centre/P95/scene scale and normalization diagnostic, sorted normalized points/colours, output dimensions and one decoded/resized sample image. This acceptance ran no SfM and no GPU training/evaluation. Fresh GLOMAP in the staged adapter, GLOMAP/COLMAP plus outer prior BA, and full staged GPU quality are **not verified on real input**; the provider adapters and train/eval assembly have synthetic CPU tests.

## Depth cache and windows

The Omega backend imports the `reconstruct_omega` module in `depth.omega_source`, defaulting to repository `third_party/vggt-omega` resolved relative to the recon package. Set this directory explicitly for an installation outside the source checkout. The CLI resolves explicit paths relative to the YAML file. `depth.weights` is an explicit local checkpoint. The adapter calls `load_model(weights, 'cuda', aggregator_frame_chunk_size=10)`, `load_and_preprocess_images(paths, mode='max_size', image_resolution=depth.resolution[0])`, then `run_inference(model, images, 'cuda')`. There is no crop or DA3 alternative. Default long edge is 512; the 16:9 input used here produces 512×288. `depth.resolution` must match the actual output grid for fusion.

`plan_windows(ids, first=40, new=30, overlap=10)` follows V1.0 in manifest order:

- `K000` contains the first `depth.first_window` frames (default 40), all new.
- Each later window takes the next `depth.new_frames` frames (default 30) and `max(depth.overlap, depth.new_frames - number_of_new_frames)` preceding frames. Default full windows therefore contain 10 shared + 30 new frames.
- The tail expands shared context to reach at least 30 frames when enough preceding frames exist; a sequence shorter than the first window remains one short window. IDs are `K%03d`.
- For 1200 consecutive IDs starting at zero, windows are `[0,40)`, `[30,70)`, …, `[1170,1200)`; the last window owns new IDs 1180–1199. New ownership covers every input ID exactly once.

Optional `depth.cache` imports existing predictions without running a model. Folder schema:

```text
windows.json
K000/prediction.npz
K001/prediction.npz
```

`windows.json` contains `windows`, a list of `{id, idx, new}`. `idx` and `new` contain manifest frame IDs; every frame must have exactly one `new` owner. Each NPZ is written with `numpy.savez_compressed` and retains **all arrays** returned by `run_inference`, plus `frame_ids[N]` matching `idx`. Current returned arrays are `depth[N,H,W,1]`, `depth_conf[N,H,W]`, `extrinsic[N,3,4]` (world-to-camera in model units), and `intrinsic[N,3,3]`. No synthetic `valid` array is added. `load_windows` reads depth, confidence and extrinsics with `allow_pickle=False`; legacy cached window IDs remain readable.

### Depth equivalence acceptance (2026-10-29)

**Verified on CPU:** the full office_gs_02 reference keyframe sequence produces exactly the reference `{id, idx, new}` list; the independent 1200-frame case and expanded-context tail pass. The depth adapter tests check shared loader arguments, compression, preservation of extra returned arrays, configuration path resolution and `load_windows` compatibility. The depth test file passed 6 tests; the complete CPU suite passed 60 tests.

**Verified on GPU:** rerunning reference windows K000/K001 of office_gs_02 (40 frames each, 512×288) through the new adapter preserves `depth` and `depth_conf` bit for bit. Camera arrays have the small nonzero differences below; whole-prediction bitwise equivalence is **not** established. Measurements used NVIDIA GeForce RTX 5060 Laptop GPU, PyTorch 2.7.1+cu128, CUDA 12.8, frame chunk 10 and `max_size` preprocessing. Shared inference source SHA-256: `6f541f51ff5cc94585419860e507c004492f607fdb77aa30851cb6c843d90da0`.

Errors are computed in float64 against the stored float32 reference predictions: absolute error `abs(new-reference)`, relative error `abs(new-reference)/abs(reference)` with 0/0 defined as 0 and nonzero/0 as infinity. Bitwise equality requires identical dtypes and identical uncompressed array bytes (not identical ZIP files); its tolerance is zero. No nonzero camera-array acceptance tolerance was specified, so these are measured discrepancies, not a claim that camera equivalence passed.

| Window | Array | Maximum absolute error | Maximum relative error | Bitwise identical |
| --- | --- | --- | --- | --- |
| K000 | depth | 0 | 0 | Yes |
| K000 | depth_conf | 0 | 0 | Yes |
| K000 | extrinsic | 1.7940998077392578e-05 | 0.00013124442924460653 | No |
| K000 | intrinsic | 0.0020751953125 | 5.507285815175488e-06 | No |
| K001 | depth | 0 | 0 | Yes |
| K001 | depth_conf | 0 | 0 | Yes |
| K001 | extrinsic | 9.000301361083984e-06 | 0.0007174010129132182 | No |
| K001 | intrinsic | 0.000640869140625 | 1.6872907156908716e-06 | No |

Timing surrounds `run_inference` with CUDA synchronization, excluding model loading, image preprocessing and NPZ compression. Peak allocated memory includes resident model weights; CUDA allocator statistics are reset before each window.

| Window | Inference seconds | Peak allocated MiB | Peak reserved MiB |
| --- | --- | --- | --- |
| K000 | 4.921412346011493 | 4121.87060546875 | 4288 |
| K001 | 4.464301345986314 | 4121.87060546875 | 4328 |

**Not verified:** the cause of the camera-array differences, downstream fused geometry or training impact, full-sequence GPU equivalence, phone preset rerun, and NX hardware equivalence. This two-window check does not establish those results.

### Downstream use

Before scale estimation, windows are restricted to training frames. Scale anchors use trajectory extent >0.3 m and positive fitted scale; shared-depth edges need at least three shared frames and ≥500 high-confidence pixels per qualifying frame. Disconnected/unanchored scale systems raise errors. No per-frame C1 fit is applied. Empty test depth slots are zero and invalid.

Fusion uses confidence above frame median, 3×3 relative depth span ≤3%, z in (0.3,4) m, stride 2; depth support is `abs(log(observed/projected))<0.03` with at least `min(2,max(seen,1))` confirmations. Partners are the undirected union of six ranked neighbors within 1.5 m and full-rotation angle <30°. Shared recon_core NumPy voxel downsampling begins at 2 cm and is enlarged until the configured cap (default 300k points); NumPy implements PLY I/O independently.

## Image-only limitations

COLMAP sequential overlap 20, quadratic overlap enabled, no loop detection, shared OPENCV camera; intrinsics/distortion refine during BA. Reports include counts for every model, largest-model registration rate and number of additional disconnected models. Partial registration is always **rejected**. Successful complete models are undistorted before depth/training. Without an external scale, exported units are arbitrary. Metric depth thresholds are then thresholds in those arbitrary units; tune/validate scale before interpreting physical geometry.

## Archive coordinates and sidecars

Keep the full fingerprint directory when archiving a run: the export stage references the checkpoint in the train stage. The prepare manifest retains source image resolution and paths; the train configuration records normalization. Exported camera arrays are world-coordinate c2w with original-resolution intrinsics. Evaluation `before`/`after` camera snapshots are in normalized training coordinates; use the train configuration's center and meters_per_unit when converting them to world units. The colored cloud and Gaussian PLY are already in world units.

## Display contract (scene schema v2)

New exports prefer `preferred_model.path = gaussians.ply` and record the actual SH degree. `preview_model` identifies the DC-only SPLAT and warns that view-dependent color is lost. Full SH PLY is mandatory; a preview-only result warns and fails completion.

`capture_cameras` contains every frame's K, original `[width,height]`, and horizontal/vertical FOV computed from the calibrated sensor edges. `capture_corridor` records centers, c2w rotations, forward axes and training IDs. Both navigation bounds must hold relative to the same training camera: ≤0.15 meters (or arbitrary exported scene units) and ≤15° full rotation. The normalized distance bound is also recorded. These are quality recommendations for consumers; the repository viewer (`viewer/`) enforces them only in guided mode.

The export directory is the contract for every downstream tool (viewer, shot rendering, evaluation, simulation); they read it through `recon.io.scene.load_scene(export_dir, width=None)`, which returns the Gaussians (metric, log scales, logit opacities, wxyz, SH as `[N,C,3]`), training and held-out capture cameras with intrinsics rescaled to `width`, `world_up`, `bounds` and the fused cloud. Rendering the loaded Gaussians reproduces the normalized training checkpoint to about 100 dB PSNR (office_gs_04, four training views, 640×360).

Top-level `world_up` is the source-world up direction: `[0,0,1]` for drone LIO scenes; for image-only SfM scenes scaled by an assumed camera height it is the fitted floor normal (`pose/report.json` `scale_assumption.plane_normal`), and viewers rotate it onto their vertical. Top-level `bounds` (`min`/`max`, 0.5/99.5 percentiles of the fused cloud per axis) is the reconstruction extent for free navigation. Optional `name`/`subtitle` come from config `export.name`/`export.subtitle`.

World coordinates are right-handed, with wxyz Gaussian quaternions; camera-local axes remain optical right/down/forward. Optional manifest `world_up` defaults to `[0,0,1]`. An explicitly different up axis is rejected on export: align the complete scene before training, or apply a proper joint scene-graph transform and inverse-rotate SH lookup directions. Do not relabel raw SfM coordinates as gravity-aligned, and never change positions without Gaussian orientations and cameras. See [display pitfalls and CPU helpers](PITFALLS.md). Existing schema-v1 exports are not retroactively modified.

## Resource and cache behavior

No resource limits or environment mutation occur at module import. Resource management belongs to the caller. CUDA operations (XFeat, Omega, train/eval) should be run under a shared GPU lock if the GPU is shared. CPU fusion also benefits from limiting BLAS threads. Stage receipts hash consumed files by content, relevant package sources, backend dependencies and parent inventories. A changed artifact fails validation. See [stage receipts and restarting a run](#stage-receipts-and-restarting-a-run).

The `bag` dependency group only installs the optional parser dependency; a bag importer is not yet exposed. Exported images/poses are the stable first-release boundary.

## Evidence index

Local source annotations only; all depth acceptance values and criteria are included above:

- Reference windows and predictions: `Data/experiments/office_gs_02_20261019/T17/omega512/kf_T15A8/windows.json` and `K000/prediction.npz`, `K001/prediction.npz` beneath that folder.
- Reference input images and checkpoint: `Data/office_gs_02_frames/inputs/rgb/%06d.png`, `Data/Model/vggt_omega_1b_512.pt`.
- New predictions and reproducible comparison script: `Data/experiments/restructure_20261029/depth_check/` (`compare.py`, `comparison.json`, `gpu.log`, `windows.json`, and the two window folders).
- Phone reference CPU inputs: `Data/experiments/vggt_routes_20261028/prepare_B0.py`, `B0_scale.json`, `B0_cameras.npz`, `cloud_B0.npz`, `prior_B0/`, and `B0_formal/` under that experiment directory. Historical floater input is `prior_B/` there.
- End-to-end video reproduction cameras/extraction reference: `open_release_repo/outputs/equivalence/e3/`（原离线包仓库的验收输出）. Real video: `Data/Room/Rec709_video_20261027_001-fix.MOV`.
- Staged CPU evidence: `Data/experiments/restructure_20261029/` contains `b0_check.yaml`, `b0_manifest.json`, `compare_b0.py`, `b0_comparison_verified.json`, `b0_metric_threads.json`, `b0_extract.yaml`, `compare_b0_extract.py`, `b0_extract_comparison.json`, `compare_b0_loading.py`, and `b0_loading_comparison.json`. The first single-thread run and its nonzero discrepancies remain in `b0_comparison.json`.

## Version 1 calibrated RGB-D and embedded poses

Use [the registered-depth preset](../../configs/registered_rgbd.yaml) and put a frame manifest alongside your copied config. The fragment shows one frame. Supply a sequence with overlapping views, proper poses and enough training observations for multiview support.

```json
{
  "schema_version": 1,
  "resolution": [640, 480],
  "world_up": [0, 0, 1],
  "calibration": {
    "camera_axes": "opencv",
    "distortion": "none",
    "pixel_centers": "integer",
    "pose_direction": "c2w",
    "pose_units": "m",
    "scale_source": "measured camera trajectory",
    "world_frame": "capture rig world"
  },
  "K": [[525, 0, 319.5], [0, 525, 239.5], [0, 0, 1]],
  "depth": {
    "unit": "mm",
    "convention": "optical_z",
    "registered_to_rgb": true,
    "max_time_delta_ns": 20000000
  },
  "frames": [{
    "frame_id": 101,
    "timestamp_ns": 1000000000,
    "path": "rgb/frame-a.png",
    "pose": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    "depth_path": "depth/frame-a.png",
    "depth_timestamp_ns": 1000000000
  }]
}
```

- Version 1 uses right/down/forward camera axes and already undistorted imagery. Shared `K` is finite, zero skew and has positive focal lengths. Supply three-channel RGB8 images. They are decoded in the stored raster orientation and emitted in RGB channel order. Convert 16-bit, grayscale or alpha-bearing inputs explicitly before import.
- `pixel_centers` accepts `integer` and `half_integer`. Supply `source_resolution: [w,h]` and optional `crop: [x,y,width,height]` when `K` refers to the source grid. The adapter shifts the principal point into the crop, converts the pixel-centre convention, then applies the pixel-centre-preserving resize to `resolution`. The RGB and registered depth files must already have that delivered raster size.
- Each frame has a unique nonnegative integer ID and an integer timestamp on one nanosecond clock. Rows are sorted by their IDs, and increasing IDs must agree with increasing time. Frozen split indices refer to the canonical result after exclusion and motion thinning. Calibrated poses accept `c2w` or `w2c` and `m`, `mm` or `relative` translations. The output stores optical c2w matrices in the declared source world. Use a unit vector for `world_up` and a traceable `scale_source`. Use relative units when scale has no known source.
- Input depth uses a single-channel PNG or numeric NPY in the RGB grids, with positive values representing a measurement. Zero, negative and nonfinite samples have no measurement. Optional `mask_path` is a same-size binary PNG or NPY with values 0/1 or 0/255. Depth units are `m`, `mm` or `encoded`, with a positive `scale_to_m` for the last case. For example, TUM raw Kinect codes at 5,000 units/m use `0.0002`. `convention` accepts optical-axis `optical_z` or Euclidean `ray_distance`. The backend converts range to z using the declared intrinsic ray.
- Association is explicit. The depth timestamp must be within the manifest's `max_time_delta_ns` on the same clock. If the registered optical camera had a different pose at the depth timestamp, supply optional `depth_pose` in the same convention. The backend forward-projects those samples to the RGB exposure and resolves competing samples by nearest z. Other cameras must be registered in advance. Without `depth_pose`, the producer is asserting that depths are already on the RGB exposure's optical rays. Clock limits detect contradictions in supplied timestamps and cannot verify a falsely declared calibration or offset.
- Holdout depth can be kept outside the manifest. The depth stage only opens selected training measurements, reports per-frame denominators, and leaves test depth slots invalid. An unusable training frame fails with its ID and measured support count. Use recorded `exclude_frames` for deliberate exclusions and account for them in the original denominator.
- Point-cloud export writes `scene.json`, `cloud.ply` and `cameras.npz` in the source coordinate system. The point cloud has no learned appearance layers or physics collision geometry. Run `recon inspect-scene "$result/export"` to read the PLY and camera archive on CPU. Use `recon.io.scene.load_scene(...).points()` when consuming it as data. The existing full-SH Gaussian export remains the entry point for the Gaussian renderer and its viewer.
- The current Fusion geometry scale gates are inherited from the original implementation. The learned-window adapter and arbitrary-coordinate Counter replay use the same historical numerical thresholds in their respective scene coordinates. The fusion report's `voxel_units` identifies those coordinates. The registered metric path uses metres. The optional missing-neighbour rule affects the support denominator, with measured pixels and the existing log-depth agreement threshold fixed. Keep it off for the default baseline.

## Stage receipts and restarting a run

```bash
python -m recon.cli run --config rgbd.yaml --through fuse
python -m recon.cli run --config rgbd.yaml --only export
python -m recon.cli inspect-scene "/path/to/rgbd_runs/<run-id>/export"
```

`--only` verifies each required predecessor from its current identity and refuses to run if one is missing, stale or corrupt. `--through` builds missing predecessors. Stage identities include consumed file contents, configuration, source and parent receipts. Repeating a completed request verifies its output hashes before reusing the attempts. Changing a display title or the unrelated Gaussian trainer settings in a point-cloud run leaves the earlier stage receipts reusable. A different output root has its own attempts and latest pointer.

Each published `<run-id>` is a view of completed attempts under the output root's `.stages/` directory. Keep the output root together so its relative stage links stay valid. Raw image references and explicit external window caches still depend on the original inputs. Generated depth is resolved from the selected attempt. Preserve symlinks when copying an output root. Video extraction, SfM and Gaussian metadata can contain absolute paths, so stages with those paths rebuild under a different output root. Use a new command after copying to republish the latest pointer. The point-cloud export folder itself can be copied and reopened independently. `latest.json` records the last successful request's terminal stage, so check `stage` when looking for a complete export.

Keep inputs and earlier attempts immutable for the entire run. The runner checks hashes at stage entry and records content hashes for all regular outputs. While later stages run, it checks file identity, size, modification and change times of earlier inputs, code and outputs before accepting a result. This detects concurrent edits on the tested local filesystem, including replacement with the same size and modification time. The output lock only serializes cooperating runners. External writers, transient changes and filesystems with delayed metadata visibility still require stable snapshots.

After an interruption, use the same command and output directory. The recorded partial attempt is kept and the retry gets a fresh attempt. When a previous artifact or published link was altered, run the request with `--repair` to rebuild invalid stages or republish the view after verifying the underlying stages:

```bash
python -m recon.cli run --config rgbd.yaml --through export --repair
```

Failed attempts are under `.stages/<stage>/<fingerprint>/<attempt>/`. Ordinary stage errors record `failure.json` beside the attempt's `result/`. A process that was killed may only leave `identity.json` and partial data. A completed attempt has `result/complete.json` with a stage identity and complete file-hash inventory. A failed command does not publish a new `latest.json`. Output generated by older pipeline versions remains readable at its original path. Maintenance stages build fresh receipts rather than accepting legacy completion markers without verified inventories.

Use a fresh CLI process after changing installed packages. Use an explicit dependency_revision for a custom native build when replacing it without a package version change. Keep configuration and inputs stable for the entire command. The output lock serializes writers in one output root. It cannot lock an unrelated program writing a source or a shared model.

The Python compatibility helpers `recon.pipeline.file_inputs` and `fingerprint` describe the legacy whole-input audit. For registered RGB-D, inspect the `identity.inputs` of the depth stage receipt to see exactly which training files were consumed.
