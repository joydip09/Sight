"""Explicit download only; never fetch weights during a camera session."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
DIGEST = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'


def install():
    path = Path(__file__).resolve().parents[1] / 'models' / 'hand_landmarker.task'
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise RuntimeError(f'Unexpected existing weights; not overwriting {path}')
        return path
    path.parent.mkdir(exist_ok=True)
    with urlopen(URL, timeout=30) as response:
        data = response.read(8_000_000)
    if sha256(data).hexdigest() != DIGEST:
        raise RuntimeError('Hand model checksum mismatch')
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        path.hardlink_to(tmp.name)
    return path


if __name__ == '__main__':
    print(install())
