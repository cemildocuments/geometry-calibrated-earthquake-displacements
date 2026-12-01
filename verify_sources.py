#!/usr/bin/env python3
"""Verify the included original data and upstream source against SHA256."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent

def main():
    manifest=json.loads((ROOT/'manifests/source_sha256.json').read_text())
    failures=[]
    for name,expected in manifest['files'].items():
        path=ROOT/name
        if not path.is_file():failures.append(f'Missing: {name}');continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:failures.append(f'Hash mismatch: {name}')
    if failures:
        print('\n'.join(failures),file=sys.stderr);return 1
    print(f"Verified {len(manifest['files'])} original data/upstream files.");return 0
if __name__=='__main__':raise SystemExit(main())
