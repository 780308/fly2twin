"""Make native-pixel plates for predeclared review crops and measured depth."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .inputs import RUN, dev_surveys, old_survey, read
from .score_dev import load, region

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def image(arr):
    if arr.dtype != np.uint8:
        arr = np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr)


def board(path, title, pairs, width=1500):
    font = ImageFont.truetype(str(FONT), 19)
    headline = ImageFont.truetype(str(FONT), 25)
    tagline_height, inset = 29, 14
    columns = len(pairs[0][1])
    width = max(width, 2 * inset + columns * (max(row[0][1].shape[1] for _, row in pairs) + inset))
    height = 70 + sum(2 * tagline_height + item[1][0][1].shape[0] + inset for item in pairs)
    canvas = Image.new("RGB", (width, height), "#18242d")
    pen = ImageDraw.Draw(canvas)
    pen.text((inset, inset), title, font=headline, fill="#f3f7fb")
    y = 65
    for label, panel in pairs:
        pen.text((inset, y), label, font=font, fill="#c3d5e5")
        y += tagline_height
        for n, (name, array) in enumerate(panel):
            x = inset + n * ((width - inset) // columns)
            pen.text((x, y), name, font=font, fill="#f3f7fb")
            canvas.paste(image(array), (x, y + tagline_height))
        y += tagline_height + panel[0][1].shape[0] + inset
    canvas.save(path)


def run(output, candidates, train=None):
    freeze = read(RUN / "audit/diagnostics.json")
    old = old_survey()
    dev = dev_surveys(old)
    output.mkdir(parents=True, exist_ok=True)
    for split, frames in freeze["known_views"].items():
        paths = train if split == "train" else candidates
        if not paths:
            continue
        survey = old if split == "train" else dev[split]
        for key, row in frames.items():
            frame = int(key)
            truth = survey.rgb(frame)
            images = {arm: load(path, split, frame)[0] for arm, path in paths.items()}
            boards = []
            for crop in row["crops"]:
                bounds = [2 * value for value in crop["xyxy"]]
                sl = region(bounds)
                boards.append((crop["label"], [("原图", truth[sl]),
                                              *[(arm, pixels[sl]) for arm, pixels in images.items()]]))
            board(output / f"{split}_{key}.png", f"{split} {key} 原生像素对照", boards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", nargs=2, action="append", metavar=("ARM", "DEV_PATH"), required=True)
    parser.add_argument("--train", nargs=2, action="append", metavar=("ARM", "PLATE_PATH"))
    args = parser.parse_args()
    run(args.output, {key: Path(path) for key, path in args.model},
        {key: Path(path) for key, path in args.train} if args.train else None)
