"""Experiment: face-specific features with InsightFace buffalo_l (ONNX, CPU).

Not used by the final submission (the stacking blend gave these models ~0 weight), kept for the ablation.

setup:  pip install insightface onnxruntime opencv-python-headless
        download https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
        and unzip it into ~/.insightface/models/buffalo_l/
usage:  python extract_face.py --data data --out feats/face.npz
then:   python model.py --cv --face

Per image: largest detected face -> InsightFace age + gender, 512-d ArcFace embedding, box size/score,
106 landmarks. Original + mirrored image averaged. Tight close-ups (face fills the frame) are missed by
the detector, so the image is padded 40% per side and retried; this recovered all 45 initial misses.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="feats/face.npz")
a = ap.parse_args()

app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "genderage", "recognition", "landmark_2d_106"],
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))


def face_feats(img):
    faces = app.get(img)
    if not faces:
        p = int(0.4 * img.shape[0])
        img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
        faces = app.get(img)
    if not faces:
        return None
    f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
    x1, y1, x2, y2 = f.bbox
    w, h = x2 - x1, y2 - y1
    lm = (f.landmark_2d_106 - np.array([x1, y1])) / np.array([w, h])
    return dict(age=float(f.age), gender=float(f.gender), emb=f.normed_embedding.astype(np.float32),
                box=np.array([w / img.shape[1], h / img.shape[0], f.det_score], np.float32),
                lm=lm.astype(np.float32).ravel())


train, test, img_path = data.load(a.data)
names = data.all_names(train, test)
out = {k: [] for k in ["age", "gender", "emb", "box", "lm", "found"]}
for i, name in enumerate(names):
    img = cv2.imread(img_path[name])
    got = [z for z in (face_feats(img), face_feats(cv2.flip(img, 1))) if z is not None]
    out["found"].append(len(got))
    if not got:
        out["age"].append(np.nan); out["gender"].append(np.nan)
        out["emb"].append(np.zeros(512, np.float32)); out["box"].append(np.zeros(3, np.float32))
        out["lm"].append(np.zeros(212, np.float32))
        continue
    out["age"].append(np.mean([z["age"] for z in got])); out["gender"].append(np.mean([z["gender"] for z in got]))
    e = np.mean([z["emb"] for z in got], 0); out["emb"].append(e / np.linalg.norm(e))
    out["box"].append(np.mean([z["box"] for z in got], 0)); out["lm"].append(got[0]["lm"])
    if i % 50 == 0:
        print(i, name, out["age"][-1], flush=True)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, names=np.array(names), **{k: np.array(v) if k in ("age", "gender", "found") else np.stack(v)
                                          for k, v in out.items()})
print("saved", a.out, "| images with no face:", int((np.array(out["found"]) == 0).sum()))
