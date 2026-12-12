"""Open the released house in a local browser."""
import argparse
import hashlib
import shutil
import tempfile
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "viewer" / "house.glb"
URL = "https://github.com/solomonalfred/3dcv_5hw/releases/download/v1.0.0/house.glb"
SHA256 = "feea15dccdccf02bc865e9e56daca92f826eb12fc1cd41f91282b743f2e77487"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def fetch():
    if MODEL.is_file() and digest(MODEL) == SHA256:
        return
    print("Скачивание модели (166 МиБ)…", flush=True)
    with tempfile.NamedTemporaryFile(dir=MODEL.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with urlopen(URL, timeout=120) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if digest(path) != SHA256:
            raise OSError("Контрольная сумма загруженной модели не совпала")
        path.replace(MODEL)
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    fetch()
    handler = partial(SimpleHTTPRequestHandler, directory=str(MODEL.parent))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
