"""Upload only manifest-verified Windsor bytes, and verify each anonymous public download."""
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
import argparse
import hashlib
import json
from pathlib import Path
import time
import requests
from media_index import CHUNK, ORIGIN, files

def transfer(path, asset, token):
    def put(index, data):
        url = f"{ORIGIN}/ingest/{path.name}/{index}"
        for attempt in range(4):
            try:
                response = requests.put(url, data=data, headers={"Authorization":f"Bearer {token}"}, timeout=(25,100),allow_redirects=False)
                if response.status_code == 204:
                    return
                raise RuntimeError(f"{path.name}/{index} upload status {response.status_code}")
            except (requests.RequestException,RuntimeError):
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    with path.open("rb") as stream:
        for i, sha in enumerate(asset["parts"]):
            data=stream.read(CHUNK)
            if hashlib.sha256(data).hexdigest()!=sha:
                raise ValueError(path.name)
            put(i,data)
    put("complete",b"")
    with requests.get(asset["url"],stream=True,timeout=(25,150)) as res:
        res.raise_for_status()
        sha=hashlib.sha256()
        n=0
        for b in res.iter_content(1<<20):
            sha.update(b)
            n+=len(b)
    if n!=asset["bytes"] or sha.hexdigest()!=asset["sha256"]:
        raise ValueError(f"Anonymous download mismatch for {path.name}")
    print(f"verified {path.name} {n} {sha.hexdigest()}",flush=True)
    return dict(file=path.name,bytes=n,sha256=sha.hexdigest(),anonymous=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    manifest=json.loads(Path(__file__).with_name("asset_manifest.json").read_text())["assets"]
    key=getpass("Upload key (hidden): ")
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks=[pool.submit(transfer,p,manifest[p.name],key) for p in files(args.work)]
        rows=[task.result() for task in tasks]
    args.receipt.write_text(json.dumps(rows,indent=2)+"\n")
