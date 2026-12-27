"""Download and verify the optional Phase 4 models without replacing unknown files."""
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / 'models'
ASSETS = {
    'depth-anything-v2-small.onnx': ('https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx', 'afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c'),
    'pose_landmarker_lite.task': ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task', '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'),
    'face_landmarker.task': ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    for name, (url, expected) in ASSETS.items():
        path = ROOT / name
        if path.exists():
            if digest(path) != expected:
                raise RuntimeError(f'{path} has an unexpected hash; refusing to overwrite it')
        else:
            temp = path.with_suffix(path.suffix + '.download')
            try:
                urllib.request.urlretrieve(url, temp)
                if digest(temp) != expected:
                    raise RuntimeError(f'Checksum mismatch: {name}')
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        print(f'OK {name} {expected}')


if __name__ == '__main__':
    main()
