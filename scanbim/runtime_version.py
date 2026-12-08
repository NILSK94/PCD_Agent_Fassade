"""Identify the loaded workflow and detect edited Python sources needing restart."""
import hashlib
from pathlib import Path

VERSION='0.5.0'
PROTOCOL_REVISION=3


def _source_hash():
    digest=hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


LOADED_SOURCE_HASH=_source_hash()


def runtime_status():
    return {'version':VERSION,'protocol_revision':PROTOCOL_REVISION,'loaded_source_hash':LOADED_SOURCE_HASH,
            'restart_required':_source_hash()!=LOADED_SOURCE_HASH}


def require_current_runtime():
    if runtime_status()['restart_required']:
        raise ValueError('ScanBIM source files have changed since the server started. Close the start window, run Start.bat again, then continue the existing scan.')
