"""Project W truth hits onto the actual top-five A reference z buffers after scoring."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

import numpy as np

from scripts.phase12.runtime import read, sha, write
from scripts.phase14.sensor.scene import pixel_rays
from scripts.phase16.gallery import K
from scripts.phase17.scene.world import cast, open_icl

root = Path(sys.argv[1]).resolve(strict=True)
work = root.parent.parent
orig = work / "phase14_robot_view/icl/main_001"
source = open_icl(work/"phase13_real2sim")
camera = {r["id"]:np.array(r["c2w"]) for r in read(orig/"lists/gallery_low.json")["frames"]}
gallery = orig/"observe/dev/A_M90/gallery"
observations = {r["id"]:r for r in read(gallery/"manifest.json")["frames"]}
poses=read(root/"truth/route17.json")["frames"]
features=read(root.parent/"deploy/route17_AlexNet_V11_001/visual/features.json")["AlexNet_V11_X"]
frozen_depth={}
pick_y,pick_x=np.mgrid[9:480:20,9:640:20]
rays=pixel_rays(np.asarray(K),640,480)[pick_y,pick_x]
records=defaultdict(list)
for pose in poses:
 q=pose["id"]
 c2w=np.asarray(pose["c2w"])
 direction=rays@c2w[:3,:3].T
 z=cast(source,c2w[:3,3],direction)["t_hit"]
 valid=np.isfinite(z)&(z>0)
 points=c2w[:3,3]+direction[valid]*z[valid,None]
 result=[]
 for item in features[q]["five"]:
  g=item["g"]
  if g not in frozen_depth:
   p=gallery/"z"/f"{g}.npy"
   assert sha(p)==observations[g]["z_sha256"]
   frozen_depth[g]=np.load(p,allow_pickle=False)
  ref=camera[g]
  camera_points=(points-ref[:3,3])@ref[:3,:3]
  depth=camera_points[:,2]
  with np.errstate(divide="ignore",invalid="ignore"):
   uv=camera_points[:,:2]/depth[:,None]*420.+(319.5,239.5)
  inside=(depth>=.05)&(depth<=10.)&(uv>=-.5).all(axis=1)&(uv<(639.5,479.5)).all(axis=1)
  u,v=np.floor(uv[inside]+.5).astype(int).T
  sampled_depth=frozen_depth[g][v,u]
  match=(sampled_depth>0)&(abs(sampled_depth-depth[inside])<=.05)
  result.append(dict(g=g,rank=item["rank"], query_w_sampled=len(points),
                     projected=int(inside.sum()), projected_on_valid_a=int((sampled_depth>0).sum()),
                     a_surface_match_5cm=int(match.sum()), a_surface_match_ratio=float(match.sum()/len(points))))
 records[pose["segment"]].append(dict(id=q,ratios=result))
summary={}
for name,segment in records.items():
 rows=[r for q in segment for r in q["ratios"]]
 summary[name]={"all_50_pair_median":median(r["a_surface_match_ratio"] for r in rows),
                "top1_pair_median":median(q["ratios"][0]["a_surface_match_ratio"] for q in segment),
                "best_of_5_median":median(max(r["a_surface_match_ratio"] for r in q["ratios"]) for q in segment),
                "best_frame_pair_ratio":max(r["a_surface_match_ratio"] for r in rows)}
print(summary)
write(root/"diagnostics/forensic_gallery.json",dict(summary=summary,records=records,
      sampling_step_px=20,reference_optical_depth_match_tolerance_m=.05,
      original_gallery_sha256=sha(gallery/"manifest.json"), eval_sha256=sha(root.parent/"confirm_eval_001/seal.json")))
