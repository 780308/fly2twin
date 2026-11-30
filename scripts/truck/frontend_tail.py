"""Review held-out view 248 and the neighboring trajectory interval in the exported MP4s."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def read_rows(path, key):
    with path.open() as stream:
        return {int(row[key]): row for row in csv.DictReader(stream)}


def collect(run, frame_id):
    view = read_rows(run / 'evaluation/final/views.csv', 'frame_id')[frame_id].copy()
    view.update(read_rows(run / 'evaluation/final/lpips.csv', 'frame_id')[frame_id])
    data = run / 'video'
    movie = cv2.VideoCapture(str(data / 'walkthrough.mp4'))
    diagnostics = read_rows(data / 'per-frame.csv', 'frame')
    images, rows = [], []
    try:
        with np.load(data / 'frames.npz') as poses:
            left, right = poses['left_train_id'], poses['right_train_id']
            captured = np.arange(len(left)) < int(poses['exploration_starts'])
            bracket = np.flatnonzero((left < frame_id) & (right > frame_id) & captured)
            if len(bracket) == 0:
                raise ValueError(f'No camera interval brackets held-out view {frame_id}')
            fps = float(poses['fps'])
            near = int(bracket[0]); end = int(poses['exploration_starts']) - 1
            indices = sorted(set([near - 2 * round(fps), near - round(fps),
                                  near - round(fps / 3), *bracket.tolist(), end]))
            for index in indices:
                movie.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = movie.read()
                if not ok or round(movie.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                    raise ValueError(f'Cannot decode frame {index} from {run}')
                thumb = cv2.resize(frame, (300, 168), interpolation=cv2.INTER_AREA)
                images.append(Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)))
                rows.append(dict(frame=index, seconds=index / fps, left=int(left[index]),
                                 right=int(right[index]), fraction=float(poses['fraction'][index]),
                                 median_z_work=float(diagnostics[index]['median_depth_work']),
                                 alpha_lt_01=float(diagnostics[index]['alpha_lt_01'])))
    finally:
        movie.release()
    return view, rows, images


def review(runs, output, frame_id):
    output.mkdir(parents=True, exist_ok=True)
    canvases, result = [], {}
    for label in ['A', 'D']:
        run = runs / f'{label}-vggt-15000'
        fixed, samples, images = collect(run, frame_id)
        result[label] = dict(fixed=fixed, decoded=samples)
        canvases.append(images)
    if [row['frame'] for row in result['A']['decoded']] != [row['frame'] for row in result['D']['decoded']]:
        raise ValueError('Video sample indices mismatch across A and D')
    canvas = Image.new('RGB', (600, len(samples) * 196), '#13171d')
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(samples):
        for j, label in enumerate(['A', 'D']):
            canvas.paste(canvases[j][i], (300*j, 196*i))
            caption = f"{label}: {row['seconds']:.2f}s  #{row['frame']}  ID {row['left']} to {row['right']}"
            draw.text((300*j + 4, 196*i + 173), caption, fill='white')
    canvas.save(output / 'tail.jpg', quality=92)
    fixed = Image.new('RGB', (900, 2 * 190), '#13171d')
    for j, label in enumerate(['A', 'D']):
        with Image.open(runs / f'{label}-vggt-15000/evaluation/final/{frame_id}-pair.jpg') as im:
            im.thumbnail((900,168), Image.Resampling.LANCZOS)
            fixed.paste(im, (0,190*j))
        ImageDraw.Draw(fixed).text((5,190*j+171), f'{label} / view {frame_id}: source | render | error', fill='white')
    fixed.save(output / 'fixed.jpg', quality=92)
    (output / 'comparison.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frame', type=int, default=248)
    args = parser.parse_args()
    review(args.runs, args.output, args.frame)
