#!/usr/bin/env python3
"""Read ZIP64 member identities and fetch Truck GT members without other scenes."""
import argparse
from binascii import crc32
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED
import zlib

from input_download import download_chunk, parse_range, query_range, verify


GT_ZIP = 'https://huggingface.co/datasets/ZipW/Training_TNT/resolve/main/trainingdata.zip'
GT_ZIP_BYTES = 6253118539


def fetch(url, start, end):
    with query_range(url, start, end) as response:
        if parse_range(response, start, end) != GT_ZIP_BYTES:
            raise ValueError('Reference GT bundle length changed')
        payload = response.content
    if len(payload) != end - start + 1:
        raise ValueError('Incomplete GT ZIP range')
    return payload


def list_members(url):
    start = GT_ZIP_BYTES - 131072
    tail = fetch(url, start, GT_ZIP_BYTES - 1)
    with TemporaryFile() as sparse:
        # Retain original offsets so ZIP64 directory records can be validated by zipfile.
        sparse.seek(start)
        sparse.write(tail)
        with ZipFile(sparse) as archive:
            all_entries = archive.infolist()
    members = {Path(member.filename).name: member for member in all_entries
               if member.filename.startswith('Truck/') and not member.is_dir()}
    if len(members) != 6:
        raise ValueError(f'Expected six Truck members, got {sorted(members)}')
    return members


def extract_member(url, member, directory, workers):
    if member.compress_type != ZIP_DEFLATED or member.flag_bits & 1:
        raise ValueError(f'Expected unencrypted deflate in {member.filename}')
    header_offset = member.header_offset
    header = fetch(url, header_offset, header_offset + 29)
    signature, *fields = struct.unpack('<4s5H3I2H', header)
    if signature != b'PK\x03\x04':
        raise ValueError(f'Wrong local member header {member.filename}')
    name_bytes, extra_bytes = fields[-2:]
    start = header_offset + 30 + name_bytes + extra_bytes
    end = start + member.compress_size
    name = Path(member.filename).name
    chunks_dir = directory / f'{name}.zip_member.ranges'
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk = 8 * 1024 ** 2
    bounds = [(a, min(a + chunk, end) - 1) for a in range(start, end, chunk)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_chunk, url, {}, a, b, chunks_dir / f'{a}-{b}', GT_ZIP_BYTES) for a, b in bounds]
        paths = [future.result() for future in futures]
    partial = directory / f'{name}.part'
    got_crc = 0
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    with partial.open('wb') as output:
        for path in paths:
            with path.open('rb') as stream:
                for compressed in iter(lambda: stream.read(1024 * 1024), b''):
                    decoded = decoder.decompress(compressed)
                    got_crc = crc32(decoded, got_crc)
                    output.write(decoded)
        tail = decoder.flush()
        got_crc = crc32(tail, got_crc)
        output.write(tail)
    if not decoder.eof or decoder.unused_data or got_crc != member.CRC:
        raise ValueError(f'{member.filename} failed the archive member CRC')
    identity = verify(partial, name, directory, member.file_size)
    identity.update(url=url, archive_member=member.filename, archive_bytes=GT_ZIP_BYTES,
                    reference_bundle_member_crc32=f'{member.CRC:08x}')
    partial.replace(directory / name)
    (directory / f'{name}.verification.json').write_text(json.dumps(identity, indent=2) + '\n')
    shutil.rmtree(chunks_dir)
    print(json.dumps(identity), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='ZIP member identity JSON')
    parser.add_argument('--url', default=GT_ZIP)
    parser.add_argument('--extract', nargs='+', metavar='TRUCK_MEMBER')
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    if args.extract and not args.directory:
        parser.error('--directory is required with --extract')
    members = list_members(args.url)
    if args.extract and set(args.extract) - set(members):
        parser.error(f'Unknown members {sorted(set(args.extract) - set(members))}')
    identity = {name: {'zip_path': member.filename, 'bytes': member.file_size,
                       'compressed_bytes': member.compress_size, 'crc32': f'{member.CRC:08x}'}
                for name, member in members.items()}
    args.output.write_text(json.dumps({'archive_url': args.url, 'archive_bytes': GT_ZIP_BYTES,
                                       'members': identity}, indent=2) + '\n')
    for name in args.extract or []:
        extract_member(args.url, members[name], args.directory, args.workers)


if __name__ == '__main__':
    main()
