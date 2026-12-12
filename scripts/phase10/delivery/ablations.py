"""Build same-camera comparisons for resolution, optimization, seeds and the depth term."""
import argparse
import json
from pathlib import Path


from .visuals import FRAMES, rgb


def make(entries, dest):
    cards=[]
    for item in entries:
        src=Path(item['renders'])
        for frame in FRAMES:
            image=rgb(src/'extra'/f'{frame:03d}.npz')
            image.save(dest/'evidence'/f"{frame:03d}_{item['id']}.webp",lossless=True)
        cards.append({k:item[k] for k in ('id','name','detail')})
    return cards


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('delivery',type=Path)
    a=p.parse_args();make(json.loads(a.config.read_text())['fixed_arms'],a.delivery)
