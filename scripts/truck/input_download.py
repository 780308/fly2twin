#!/usr/bin/env python3
"""Fetch public Truck sources, validate transfer bytes and preserve range chunks."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
from time import sleep
from urllib.parse import urlencode, urljoin
from zipfile import BadZipFile, ZipFile

import requests


from input_sources import FILES, GOOGLE, INRIA, OBSERVED_BYTES


class ConfirmationForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.inputs = {}
        self.active = False

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == 'form':
            self.active = values.get('id') == 'download-form'
            if self.active:
                self.action = html.unescape(values['action'])
        if self.active and tag == 'input' and values.get('name'):
            self.inputs[values['name']] = values.get('value', '')

    def handle_endtag(self, tag):
        if tag == 'form':
            self.active = False


def url_for(name):
    entry = FILES[name]
    if entry is None:
        return INRIA, {}
    file_id, key = entry
    if not file_id:
        raise ValueError(f'{name} has no standalone official link; specify a download URL')
    params = dict(id=file_id)
    if key:
        params['resourcekey'] = key
    params.update(export='download', confirm='t')
    return f'{GOOGLE}?{urlencode(params)}', params


def query_range(url, start, end, params=None):
    with requests.Session() as session:
        headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
        response = session.get(url, headers=headers, stream=True, timeout=(15, 45))
        if response.status_code == 200 and 'text/html' in response.headers.get('Content-Type', ''):
            form = ConfirmationForm()
            form.feed(response.text)
            if form.action:
                next_url = urljoin(response.url, form.action)
                if next_url.startswith(GOOGLE) or next_url.startswith('https://drive.google.com/'):
                    fields = {**(params or {}), **form.inputs}
                    return session.get(next_url, params=fields, headers=headers, stream=True, timeout=(15, 45))
        return response


def parse_range(response, start, end):
    content_range = response.headers.get('Content-Range', '')
    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range)
    if response.status_code != 206 or not match:
        mime = response.headers.get('Content-Type', '')
        disposition = response.headers.get('Content-Disposition', '')
        if response.status_code == 200 and disposition and 'text/html' not in mime and start == 0:
            length = int(response.headers.get('Content-Length', '0'))
            if length > 0 and end >= length - 1:
                return length
        note = ''
        if 'text/html' in mime:
            match = re.search(r'<title>(.*?)</title>', response.text, re.I | re.S)
            if match:
                note = f', page title {html.unescape(match.group(1))!r}'
        raise OSError(f'HTTP {response.status_code}, type {mime}, Content-Range {content_range!r}{note}')
    got_start, got_end, total = map(int, match.groups())
    if got_start != start or got_end != min(end, total - 1):
        raise OSError(f'Unexpected Content-Range {content_range!r}, expected range {start}-{end}')
    return total


def download_chunk(url, params, start, end, destination, total):
    size = end - start + 1
    if destination.exists() and destination.stat().st_size == size:
        return destination
    temporary = destination.with_suffix('.part')
    for trial in range(4):
        try:
            existing = temporary.stat().st_size if temporary.exists() else 0
            if existing == size:
                temporary.replace(destination)
                return destination
            if existing > size:
                temporary.unlink()
                existing = 0
            request_start = start + existing
            # Request the same already-tested range for objects below the initial probe size.
            request_end = 65535 if request_start == 0 and total <= 65536 else end
            with query_range(url, request_start, request_end, params) as response:
                if parse_range(response, request_start, request_end) != total:
                    raise OSError('Remote object size changed during transfer')
                with temporary.open('ab') as output:
                    for chunk in response.iter_content(128 * 1024):
                        output.write(chunk)
            if temporary.stat().st_size != size:
                raise OSError(f'Incomplete range {start}-{end}')
            temporary.replace(destination)
            return destination
        except (requests.RequestException, OSError) as exc:
            if trial == 3:
                raise OSError(f'Range {start}-{end}: {exc}') from exc
            sleep(2 ** trial)


def verify(path, name, directory, size, expected_sha256=None, transfer_md5=None):
    if path.stat().st_size != size:
        raise ValueError(f'Unexpected size {path}')
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open('rb') as stream:
        first = stream.read(16)
        stream.seek(0)
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            sha.update(chunk)
            md5.update(chunk)
    if first.lstrip().startswith(b'<'):
        raise ValueError(f'HTML in place of payload {path}')
    details = dict(bytes=size, sha256=sha.hexdigest(), md5=md5.hexdigest())
    if expected_sha256:
        if details['sha256'] != expected_sha256:
            raise ValueError(f'Source SHA-256 mismatch for {name}: {expected_sha256} != {details["sha256"]}')
        details['expected_sha256'] = expected_sha256
    if transfer_md5:
        if transfer_md5 != details['md5']:
            raise ValueError(f'Storage origin MD5 mismatch for {name}')
        details['storage_origin_md5'] = transfer_md5
    if name in ('Truck.mp4', 'Truck.zip'):
        sums_name = 'video_set_md5.chk' if name.endswith('.mp4') else 'image_sets_md5.chk'
        official = directory / sums_name
        if official.is_file():
            rows = [row for row in official.read_text().splitlines() if name in row]
            if len(rows) != 1:
                raise ValueError(f'Cannot identify checksum for {name} in {official}')
            expected = rows[0].split()[0].lower()
            if expected != details['md5']:
                raise ValueError(f'Official MD5 mismatch for {name}: {expected} != {details["md5"]}')
            details['official_md5'] = expected
        else:
            details['official_md5'] = None
    if name.endswith('.zip'):
        with ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f'CRC failure in {bad}')
            details['zip_crc'] = 'pass'
            details['zip_members'] = len(archive.infolist())
    elif name.endswith('.mp4') and first[4:8] != b'ftyp':
        raise ValueError(f'Unexpected MP4 signature {path}')
    elif name.endswith('.ply') and not first.startswith(b'ply\n'):
        raise ValueError(f'Unexpected PLY signature {path}')
    elif name.endswith('.json'):
        json.loads(path.read_text())
    elif name.endswith('.chk') and not re.search(r'^[a-f0-9]{32}.*Truck', path.read_text(), re.M):
        raise ValueError(f'Expected official Truck MD5 entry in {path}')
    return details


def extract_truck(archive, destination):
    if destination.exists():
        return
    staging = destination.with_name(destination.name + '.part')
    staging.mkdir(parents=True, exist_ok=True)
    prefix = Path('tandt/truck')
    for member in archive.infolist():
        path = Path(member.filename)
        if not path.is_relative_to(prefix):
            continue
        relative = path.relative_to(prefix)
        if member.is_dir():
            continue
        final = (staging / relative).resolve()
        if not final.is_relative_to(staging.resolve()):
            raise ValueError(f'Unsafe ZIP path {member.filename}')
        final.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, final.open('wb') as output:
            shutil.copyfileobj(source, output)
    if len(list((staging / 'images').glob('*.jpg'))) != 251:
        raise ValueError('Expected 251 Truck JPG files in Inria archive')
    staging.replace(destination)


def extract_priority_truck(parts, size, destination):
    """The Truck local entries and full central directory are in this archive suffix."""
    if destination is None or destination.exists():
        return
    with (destination.parent / 'tandt_truck_suffix.zip.part').open('wb') as suffix:
        for part in parts:
            with part.open('rb') as stream:
                shutil.copyfileobj(stream, suffix)
    path = destination.parent / 'tandt_truck_suffix.zip.part'
    with ZipFile(path) as archive:
        members = [member for member in archive.infolist() if member.filename.startswith('tandt/truck/')]
        if not members or min(member.header_offset for member in members) < 0:
            raise ValueError(f'Inria suffix did not contain entire Truck region ({size} bytes total)')
        extract_truck(archive, destination)
    path.unlink()


def download(name, directory, workers, chunk_size, early_truck, source_url=None, expected_sha256=None):
    final = directory / name
    url, params = (source_url, {}) if source_url else url_for(name)
    transfer_md5 = None
    source_revision = None
    for attempt in range(3):
        try:
            with query_range(url, 0, 65535, params) as response:
                size = parse_range(response, 0, 65535)
                advertised = re.search(r'(?:^|,\s*)md5=([^,]+)', response.headers.get('x-goog-hash', ''))
                if advertised:
                    transfer_md5 = base64.b64decode(advertised.group(1), validate=True).hex()
                source_revision = next((hop.headers['x-repo-commit'] for hop in response.history
                                        if 'x-repo-commit' in hop.headers), None)
            break
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    print(f'{name}: {size} bytes from HTTP range', flush=True)
    if final.exists():
        try:
            details = verify(final, name, directory, size, expected_sha256, transfer_md5)
        except (ValueError, BadZipFile):
            quarantine = directory / 'invalid'
            quarantine.mkdir(exist_ok=True)
            final.rename(quarantine / f'{name}.{final.stat().st_mtime_ns}')
        else:
            if name == 'tandt_db.zip' and early_truck:
                with ZipFile(final) as archive:
                    extract_truck(archive, early_truck)
            return details | {'url': url} | ({'source_revision': source_revision} if source_revision else {})

    chunk_dir = directory / f'{name}.ranges'
    chunk_dir.mkdir(exist_ok=True)
    partial = directory / f'{name}.part'
    ranges = [(start, min(start + chunk_size - 1, size - 1)) for start in range(0, size, chunk_size)]
    priority = []
    if name == 'tandt_db.zip' and size == 682628995 and early_truck is not None:
        priority = [row for row in ranges if row[1] >= 524654980]
    remaining = [row for row in ranges if row not in priority]
    parts = {start: chunk_dir / f'{start}-{end}' for start, end in ranges}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_chunk, url, params, start, end, parts[start], size): start
            for start, end in priority + remaining
        }
        pending_priority = {start for start, _ in priority}
        for future in as_completed(futures):
            future.result()
            start = futures[future]
            if start in pending_priority:
                pending_priority.remove(start)
                if not pending_priority:
                    extract_priority_truck([parts[a] for a, _ in priority], size, early_truck)
                    print('tandt_db.zip: Truck members extracted with per-member CRC; full CRC is pending', flush=True)
    with partial.open('wb') as output:
        for start, _ in ranges:
            with parts[start].open('rb') as stream:
                shutil.copyfileobj(stream, output)
    try:
        details = verify(partial, name, directory, size, expected_sha256, transfer_md5)
    except (ValueError, BadZipFile):
        quarantine = directory / 'invalid'
        quarantine.mkdir(exist_ok=True)
        token = partial.stat().st_mtime_ns
        partial.rename(quarantine / f'{name}.part.{token}')
        chunk_dir.rename(quarantine / f'{name}.ranges.{token}')
        raise
    partial.replace(final)
    if name == 'tandt_db.zip' and early_truck and not early_truck.exists():
        with ZipFile(final) as archive:
            extract_truck(archive, early_truck)
    shutil.rmtree(chunk_dir)
    return details | {'url': url} | ({'source_revision': source_revision} if source_revision else {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--early-truck', type=Path)
    parser.add_argument('--verify-local', action='store_true', help='verify a completed file already in the cache')
    parser.add_argument('--source-url', help='documented alternate source for the same file')
    parser.add_argument('--expected-sha256', help='published source SHA-256, verified before promotion')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--chunk-mib', type=int, default=24)
    parser.add_argument('name', choices=FILES)
    args = parser.parse_args()
    if min(args.workers, args.chunk_mib) < 1:
        parser.error('--workers and --chunk-mib must be positive')
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.verify_local:
        if args.name not in OBSERVED_BYTES:
            parser.error('This source has no recorded exact length for offline verification')
        path = args.directory / args.name
        details = verify(path, args.name, args.directory, OBSERVED_BYTES[args.name], args.expected_sha256)
        details['received_from'] = args.source_url or 'preexisting local file'
        if args.early_truck and args.name == 'tandt_db.zip':
            with ZipFile(path) as archive:
                extract_truck(archive, args.early_truck)
    else:
        details = download(args.name, args.directory, args.workers, args.chunk_mib * 1024 ** 2,
                           args.early_truck, args.source_url, args.expected_sha256)
    report = args.directory / f'{args.name}.verification.json'
    report.write_text(json.dumps(details, indent=2) + '\n')
    print(json.dumps(details), flush=True)


if __name__ == '__main__':
    main()
