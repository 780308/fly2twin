"""Fetch and verify the official NVIDIA sample, supporting proxies with per-response limits."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL='https://developer.download.nvidia.com/ProGraphics/nvpro-samples/flowers_1.zip'
SIZE=125568178
SHA='f93c67e5c750e27e65aff88cb3ff26c61be2805178b9f643cb519b2b49178726'
CHUNK=4*1024*1024


def block(i):
    start=i*CHUNK
    end=min(SIZE,start+CHUNK)-1
    request=Request(f'{URL}?part={i}',headers={'Range':f'bytes={start}-{end}'})
    for attempt in range(4):
        try:
            with urlopen(request,timeout=60) as response:
                data=response.read()
                if response.status!=206 or response.headers['Content-Range']!=f'bytes {start}-{end}/{SIZE}' or len(data)!=end-start+1:
                    raise OSError('Unexpected HTTP range')
                return data
        except OSError:
            if attempt==3:
                raise


def main(root):
    root.mkdir(parents=True,exist_ok=True)
    archive=root/'flowers.full.zip'
    if not archive.exists():
        temp=archive.with_suffix('.part')
        with ThreadPoolExecutor(4) as pool,temp.open('wb') as out:
            for data in pool.map(block,range((SIZE+CHUNK-1)//CHUNK)):
                out.write(data)
        with temp.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA:
                raise ValueError('Official archive digest differs')
        temp.replace(archive)
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA:
            raise ValueError('Unexpected archive')
    with ZipFile(archive) as zipfile:
        for name in ('flowers_1/flowers_1.ply','flowers_1/license_cc_by_4.0.html'):
            path=root/name
            path.parent.mkdir(exist_ok=True)
            with zipfile.open(name) as inp, path.open('wb') as out:
                shutil.copyfileobj(inp,out)


if __name__=='__main__':
    main(Path(sys.argv[1]))
