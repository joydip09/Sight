"""Explicit, verified installation of local OMNI assets."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE='https://github.com/ultralytics/assets/releases/download/v8.4.0/'
FILES={
    'yoloe-26s-seg.pt':'48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654',
    'mobileclip2_b.ts':'35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f',
    'yolo26n.pt':'9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef',
}


def install():
    root=Path(__file__).resolve().parents[1]/'models'
    root.mkdir(exist_ok=True)
    for name,digest in FILES.items():
        path=root/name
        if not path.exists():
            with NamedTemporaryFile(dir=root) as tmp, urlopen(BASE+name,timeout=45) as stream:
                while chunk:=stream.read(1024**2):
                    tmp.write(chunk)
                tmp.seek(0)
                if hashlib.file_digest(tmp,'sha256').hexdigest()!=digest:
                    raise ValueError(f'Bad download: {name}')
                path.hardlink_to(tmp.name)
        with path.open('rb') as source:
            if hashlib.file_digest(source,'sha256').hexdigest()!=digest:
                raise ValueError(f'Unexpected file: {path}; not overwriting')
        print('verified',path)


if __name__=='__main__':
    install()
