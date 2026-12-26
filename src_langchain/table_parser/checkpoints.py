"""Content-addressed, validated stage results written with atomic replacement."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .telemetry import span


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf8')).hexdigest()


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent,
                                         prefix=path.name+'.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, separators=(',', ':'))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Checkpoints:
    def __init__(self, directory, identity, fresh=False):
        self.directory = Path(directory)
        self.identity = identity
        self.fresh = fresh
        self.hits = 0

    def key(self, stage, inputs):
        return digest(dict(stage=stage, identity=self.identity, inputs=inputs))

    def get(self, stage, inputs, valid):
        if self.fresh:
            return None
        path = self.directory/stage/(self.key(stage, inputs)+'.json')
        try:
            envelope = json.loads(path.read_text('utf8'))
            value = envelope['value']
            if envelope.get('key') != self.key(stage, inputs) or not valid(value):
                return None
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            return None
        self.hits += 1
        with span('document.checkpoint_hit', {'checkpoint_stage': stage}):
            pass
        return value

    def put(self, stage, inputs, value, valid):
        if valid(value):
            key = self.key(stage, inputs)
            atomic_save(self.directory/stage/(key+'.json'), dict(key=key, value=value))
