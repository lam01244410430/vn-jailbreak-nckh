import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO


@contextmanager
def atomic_file(path: Path) -> Iterator[BinaryIO]:
    """Publish a complete file on the destination filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
            if os.name == "posix":
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            temp.unlink(missing_ok=True)


def cached_translation(
    directory: Path,
    settings: dict[str, object],
    text: str,
    language: str,
    generate: Callable[[], str],
) -> str:
    key = json.dumps([settings, text, language], sort_keys=True, ensure_ascii=False)
    path = directory / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
    try:
        cached = json.loads(path.read_bytes())
    except FileNotFoundError:
        result = generate()
        if not isinstance(result, str):
            raise TypeError("Translation generator must return text.")
        with atomic_file(path) as stream:
            stream.write(json.dumps(result, ensure_ascii=False).encode())
        return result
    if not isinstance(cached, str):
        raise ValueError(f"Cached translation is not text: {path.name}.")
    return cached
