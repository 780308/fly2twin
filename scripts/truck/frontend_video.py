"""Select Truck views by decoded PTS and keep the full candidate ledger."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time

import av
import cv2
import numpy as np

from recon.video.extract_frames import extract, is_hdr, probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bins', type=int, default=251)
    parser.add_argument('--long-edge', type=int, default=1280)
    parser.add_argument('--scan-width', type=int, default=384)
    parser.add_argument('--expected-md5', help='verify the source against the published checksum before decoding')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    video = args.video.resolve()
    if args.expected_md5:
        with video.open('rb') as stream:
            observed = hashlib.file_digest(stream, 'md5').hexdigest()
        if observed != args.expected_md5.lower():
            raise ValueError(f'Video MD5 mismatch: {observed}')
    meta = probe(video)
    elapsed = time.monotonic()
    cv2.setNumThreads(1)
    if meta['rotation']:
        raise ValueError('Validate the sharpness scan orientation on rotated footage first.')
    height = max(2, round(args.scan_width * meta['height'] / meta['width'] / 2) * 2)
    pts, scores = [], []
    scan_path = args.out / 'decoded_scan.npz'
    last_stat = (video.stat().st_size, video.stat().st_mtime_ns)
    if scan_path.exists():
        with np.load(scan_path) as data:
            if tuple(data['stat']) != last_stat or int(data['scan_width']) != args.scan_width:
                raise ValueError('Cached PTS scan refers to a different input or width.')
            pts, scores = data['pts'], data['scores']
            time_base = Fraction(str(data['time_base']))
    else:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'AUTO'
            stream.codec_context.thread_count = 4
            time_base = stream.time_base
            for index, frame in enumerate(container.decode(stream)):
                if frame.pts is None or frame.time_base != time_base or frame.is_corrupt:
                    raise ValueError(f'Invalid timestamp or corrupt decoded frame {index}')
                gray = frame.reformat(width=args.scan_width, height=height, format='gray',
                                      interpolation='AREA').to_ndarray()
                scores.append(cv2.Laplacian(gray, cv2.CV_32F).var(dtype=np.float64))
                pts.append(int(frame.pts))
                if index and index % 1000 == 0:
                    print(f'Scanned {index + 1} frames', flush=True)
            if stream.frames and stream.frames != len(pts):
                raise RuntimeError(f'Stream declares {stream.frames} frames, decoded {len(pts)}')
        pts, scores = np.asarray(pts, np.int64), np.asarray(scores)
        if len(pts) < args.bins or not np.all(np.diff(pts) > 0):
            raise ValueError('Too few decoded views or non-increasing presentation timestamps.')
        np.savez(scan_path, pts=pts, scores=scores, time_base=str(time_base),
                 scan_width=args.scan_width, stat=last_stat)
    # Half-open time bins plus one PTS tick include the final frame.
    edges = np.linspace(pts[0], pts[-1] + 1, args.bins + 1)
    bounds = np.searchsorted(pts, edges)
    picks = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end <= start:
            raise ValueError('One PTS bin has no observation. Reduce the number of bins.')
        picks.append(int(start + np.argmax(scores[start:end])))
    chosen = set(picks)
    with (args.out / 'candidates.csv').open('w', newline='') as f:
        ledger = csv.writer(f)
        ledger.writerow(['source_frame', 'pts', 'time_base', 'bin', 'laplacian_variance', 'selected'])
        for index, (p, sharpness) in enumerate(zip(pts, scores)):
            ledger.writerow([index, p, str(time_base), np.searchsorted(bounds[1:], index, side='right'),
                             float(sharpness), int(index in chosen)])
    hdr = is_hdr(meta, 'auto')
    info = extract(video, args.out, picks, picks, meta, hdr, args.long_edge, 2)
    frames = []
    for index in picks:
        path = (args.out / 'frames_sfm' / f'{index:05d}.jpg').resolve()
        frames.append(dict(frame_id=index, source_frame_index=index,
                           timestamp_ns=round(int(pts[index]) * time_base * 1_000_000_000),
                           pts=int(pts[index]), time_base=str(time_base),
                           sharpness=float(scores[index]), path=str(path)))
    sample = cv2.imread(frames[0]['path'])
    sampled_bins = []
    tiles = []
    for j in (0, len(picks) // 2, len(picks) - 1):
        start, end = bounds[j:j+2]
        selected = picks[j]
        selected_frame = frames[j]
        thumb = cv2.resize(cv2.imread(selected_frame['path']), (320, 180), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, f"bin {j+1}  frame {selected}  {float(pts[selected]*time_base):.2f}s",
                    (8,169), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(thumb)
        sampled_bins.append(dict(bin=j, first_frame=int(start), last_frame=int(end-1),
                                 selected_frame=selected, selected_pts=int(pts[selected]),
                                 median_sharpness=float(np.median(scores[start:end])),
                                 selected_sharpness=float(scores[selected])))
    if not cv2.imwrite(str(args.out / 'first_middle_last.jpg'),np.hstack(tiles)):
        raise OSError('Cannot write sampled video views')
    record = dict(source=meta, verified_source_md5=args.expected_md5, resolution=[sample.shape[1], sample.shape[0]], frames=frames,
                  source_frame_count=len(pts), first_pts=int(pts[0]), last_pts=int(pts[-1]),
                  time_base=str(time_base), hdr_tonemapped=hdr,
                  preprocessing='maximum Laplacian variance in each equal PTS interval; Lanczos long-edge resize, JPEG q=2',
                  bins=args.bins, long_edge=args.long_edge, scan_width=args.scan_width, sfm_multiple=1,
                  train_subset='all selected except 7::8 development', seconds=time.monotonic() - elapsed,
                  first_middle_last_bins=sampled_bins, extraction=info)
    (args.out / 'timestamps.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: v for k,v in record.items() if k not in ('source','frames')}), flush=True)


if __name__ == '__main__':
    main()
