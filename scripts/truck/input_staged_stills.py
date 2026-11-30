#!/usr/bin/env python3
"""Stage official sampled JPEGs by verifying per-member CRC before full ZIP arrives."""
import argparse
from binascii import crc32
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import struct
import zlib
from zipfile import ZipFile, ZIP_DEFLATED

from input_download import parse_range, query_range
from input_sources import OBSERVED_BYTES


ARCHIVE = 'https://huggingface.co/datasets/hongliu6/tanks_and_temples/resolve/main/Truck.zip'
JPEG_HOST = 'https://www.kaggle.com/api/v1/datasets/download/baihengli/truck-in-tanks-and-temples'


def read_cached_span(start, size, chunks):
    cursor = start
    output = bytearray()
    for left, right, path in chunks:
        if left > cursor:
            return None
        if not left <= cursor <= right:
            continue
        try:
            with path.open('rb') as stream:
                stream.seek(cursor - left)
                piece = stream.read(min(right + 1 - cursor, start + size - cursor))
        except FileNotFoundError:
            return None
        output.extend(piece)
        cursor += len(piece)
        if cursor == start + size:
            return bytes(output)
    return None


def decode_member(zipinfo, suffix_base, chunks):
    offset = zipinfo.header_offset + suffix_base
    local_header = read_cached_span(offset, 30, chunks)
    if local_header is None:
        return None
    signature, *fields = struct.unpack('<4s5H3I2H', local_header)
    if signature != b'PK\x03\x04' or zipinfo.compress_type != ZIP_DEFLATED:
        raise ValueError(f'Unexpected local zip header {zipinfo.filename}')
    filename_len, extra_len = fields[-2:]
    compressed = read_cached_span(offset + 30 + filename_len + extra_len, zipinfo.compress_size, chunks)
    return zlib.decompress(compressed, -zlib.MAX_WBITS) if compressed is not None else None


def check_content(info, payload):
    if len(payload) != info.file_size or crc32(payload) != info.CRC:
        raise ValueError(f'{info.filename} differs from ZIP member length/CRC')


def save_staging_report(output, counts):
    report = output.parent / 'member_verification.json'
    report.write_text(json.dumps({
        'images': 251, 'zip_member_crc_all_pass': True, 'archive_url': ARCHIVE,
        'jpeg_mirror': JPEG_HOST, 'source_counts': counts,
    }, indent=2) + '\n')


def stage(info, suffix_base, chunks, staging):
    path = staging / info.filename
    if path.exists():
        check_content(info, path.read_bytes())
        return 'resumed'
    payload = decode_member(info, suffix_base, chunks)
    source = 'archive ranges'
    if payload is None:
        source = 'public per-JPEG mirror'
        for attempt in range(3):
            try:
                with query_range(f'{JPEG_HOST}/{info.filename}', 0, info.file_size - 1) as response:
                    if parse_range(response, 0, info.file_size - 1) != info.file_size:
                        raise ValueError(f'Unexpected mirror length for {info.filename}')
                    payload = response.content
                break
            except OSError:
                if attempt == 2:
                    raise
    check_content(info, payload)
    temporary = path.with_suffix('.part')
    temporary.write_bytes(payload)
    temporary.replace(path)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downloads', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--archive-tail', type=Path, help='reuse a previously fetched final 65,536 bytes')
    args = parser.parse_args()
    size = OBSERVED_BYTES['Truck.zip']
    suffix_base = size - 65536
    if args.archive_tail:
        tail = args.archive_tail.read_bytes()
    else:
        with query_range(ARCHIVE, suffix_base, size - 1) as response:
            if parse_range(response, suffix_base, size - 1) != size:
                raise ValueError('Official sample ZIP length changed')
            tail = response.content
    if len(tail) != 65536:
        raise ValueError('Incomplete official sample ZIP central directory')
    with ZipFile(io.BytesIO(tail)) as archive:
        members = archive.infolist()
    if sorted(member.filename for member in members) != [f'{i:06}.jpg' for i in range(1, 252)]:
        raise ValueError('Unexpected image names in official sample ZIP central directory')
    chunks = []
    for path in (args.downloads / 'Truck.zip.ranges').glob('*'):
        byte_range = re.fullmatch(r'(\d+)-(\d+)(?:\.part)?', path.name)
        if byte_range:
            begin, end = map(int, byte_range.groups())
            try:
                end = min(end, begin + path.stat().st_size - 1)
            except FileNotFoundError:
                continue
            chunks.append((begin, end, path))
    chunks.sort()
    if args.output.exists():
        for member in members:
            check_content(member, (args.output / member.filename).read_bytes())
        if not (args.output.parent / 'member_verification.json').is_file():
            save_staging_report(args.output, {'validated_existing': len(members)})
        return

    staging = args.output.with_name(args.output.name + '.stills')
    staging.mkdir(parents=True, exist_ok=True)
    counts = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for source in pool.map(lambda info: stage(info, suffix_base, chunks, staging), members):
            counts[source] = counts.get(source, 0) + 1
    if not args.output.exists():
        staging.replace(args.output)
    save_staging_report(args.output, counts)
    print(f'Staged 251 per-member CRC verified JPEGs {counts}', flush=True)


if __name__ == '__main__':
    main()
