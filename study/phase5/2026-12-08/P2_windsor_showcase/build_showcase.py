"""Build a relocatable GitHub Pages showcase from the approved frozen source assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image

MODULE=Path(__file__).resolve().parent
REPO=MODULE.parents[3]
def dump(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    p4=args.work/"phase4_20261208"
    package=p4/"w3_final_512_42_01"
    src=package/"showcase"
    train=p4/"w1_windsor_512_s42_r2"
    manifest=json.loads((MODULE/"asset_manifest.json").read_text())
    assets=manifest["assets"]
    public={name:item["url"] for name,item in assets.items()}
    shutil.copytree(REPO/"viewer",out/"viewer",dirs_exist_ok=True,ignore=shutil.ignore_patterns("tools","README.md","*.map","__pycache__"))
    shutil.copy(REPO/"weekly/2026-11-29/vendor/OrbitControls.js",out/"orbit.js")
    scene=json.loads((package/"asset/export/scene-web.json").read_text())
    for k in ("checkpoint","preview","preview_sh_degree","preview_model"):
        scene.pop(k,None)
    scene.update(cloud=public["cloud.ply"],gaussians=public["gaussians.ply"],cameras=public["cameras.npz"])
    scene["preferred_model"]["path"]=public["gaussians.ply"]
    scene["web_assets"]={q:public["high.spz" if q=="high" else "medium.spz"] for q in ("low","medium","high")}
    dump(out/"scene-web.json",scene)
    surface_html=(src/"surface.html").read_text().replace('"/viewer/','"./viewer/').replace('"/surface-inspector.js"','"./surface-inspector.js"').replace('href="/"','href="./"')
    (out/"surface.html").write_text(surface_html)
    inspector=(REPO/"scripts/truck/web/surface-inspector.js").read_text().replace("from '/viewer/","from './viewer/").replace("from '/orbit.js'","from './orbit.js'")
    inspector=inspector.replace("const dir='/'+run+'/surface/';","const dir='./';").replace("dir+'collision.obj'",repr(public["collision.obj"])).replace("dir+'surface.ply'",repr(public["surface.ply"])).replace("'/'+run+'/asset/scene.json'","'./scene-web.json'")
    (out/"surface-inspector.js").write_text(inspector)
    report=json.loads((src/"windsor/surface/asset.json").read_text());report["source_gaussian_scene"]="./scene-web.json"
    dump(out/"asset.json",report)
    (out/"images").mkdir(exist_ok=True)
    for label,run in [("early",train/"checkpoints/step-02000"),("final",train)]:
        with Image.open(run/"evaluation/ply-1024/2623.png") as im:
            im.convert("RGB").save(out/"images"/(label+".jpg"),quality=90,optimize=True)
    html=(MODULE/"index.html").read_text().replace('<base href="https://780308.github.io/fly2twin/showcase/windsor/">', "")
    (out/"index.html").write_text(html)
    shutil.copy(MODULE/"asset_manifest.json",out/"asset_manifest.json")
    hashes={}
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.name!="site_files.sha256":
            data=f.read_bytes()
            if f.suffix in (".html",".js",".json") and any(w in data for w in (b"/home/dongxianghong",b"127.0.0.1",b"localhost")):
                raise ValueError(f"Local-only reference in {f.relative_to(out)}")
            hashes[str(f.relative_to(out))]=hashlib.sha256(data).hexdigest()
    (out/"site_files.sha256").write_text("".join(f"{sha}  {name}\n" for name,sha in hashes.items()))
    print(len(hashes),"published files")

if __name__=="__main__":
    main()
