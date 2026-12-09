"""Download the OpenCLIP LAION-400M checkpoints from GitHub releases and verify their SHA-256.

The hash prefix is part of each file name (e.g. ...-55e67d44.pt), so a truncated download is detected.
usage: python download_weights.py [--out weights]
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/"
WEIGHTS = {
    "ViT-B-16": "vit_b_16-laion400m_e32-55e67d44.pt",   # ~600 MB
    "ViT-L-14": "vit_l_14-laion400m_e32-3d133497.pt",   # ~1.7 GB
}


def sha_ok(p: Path) -> bool:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().startswith(p.stem.split("-")[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for fname in WEIGHTS.values():
        p = out / fname
        for _ in range(4):
            if p.exists() and sha_ok(p):
                break
            print("downloading", fname, flush=True)
            urllib.request.urlretrieve(URL + fname, p)
        if not sha_ok(p):
            raise SystemExit(f"{fname}: checksum mismatch after retries")
        print("ok", fname)


if __name__ == "__main__":
    main()
