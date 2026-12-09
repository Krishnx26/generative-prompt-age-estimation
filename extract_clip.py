"""Extract CLIP image embeddings (3 views per image) and zero-shot age text embeddings.

usage: python extract_clip.py --data data --model ViT-B-16 \
           --weights weights/vit_b_16-laion400m_e32-55e67d44.pt --out feats/clip_b16.npz

Views: full frame, horizontal mirror, and a central crop shifted up toward the face.
Output .npz: names (row order = training then test), img (n, 3, d) unit-norm embeddings,
text (110, d) embeddings for ages 1..110, text_ages, logit_scale.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

import data

TEMPLATES = ["a photo of a {} year old person.",
             "a portrait of a {}-year-old.",
             "a close-up photo of the face of a {} year old."]


def views(im):
    w, h = im.size
    c = 0.125
    crop = im.crop((int(w * c), int(h * c * 0.6), int(w * (1 - c)), int(h * (1 - c * 1.4))))
    return [im, ImageOps.mirror(im), crop]


def extract(names, img_path, model_name, weights, device, batch=16):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=str(weights))
    model = model.to(device).eval()
    tok = open_clip.get_tokenizer(model_name)
    feats = np.zeros((len(names), 3, model.visual.output_dim), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(names), batch):
            x = torch.stack([preprocess(v) for f in names[s:s + batch]
                             for v in views(Image.open(img_path[f]).convert("RGB"))]).to(device)
            f = model.encode_image(x).float()
            f = f / f.norm(dim=-1, keepdim=True)
            feats[s:s + batch] = f.reshape(-1, 3, f.shape[-1]).cpu().numpy()
            if s % 160 == 0:
                print(f"  {model_name}: {s}/{len(names)}  {time.time() - t0:.0f}s", flush=True)
        ages = np.arange(1, 111)
        T = []
        for t in TEMPLATES:
            e = model.encode_text(tok([t.format(a) for a in ages]).to(device)).float()
            T.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        text = np.mean(T, 0)
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        scale = float(model.logit_scale.exp())
    print(f"  done {model_name} in {time.time() - t0:.0f}s")
    return dict(names=np.array(names), img=feats, text=text.astype(np.float32), text_ages=ages, logit_scale=scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", required=True, help="open_clip architecture, e.g. ViT-B-16 or ViT-L-14")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, img_path = data.load(a.data)
    names = data.all_names(train, test)
    out = Path(a.out)
    if out.exists() and list(np.load(out)["names"]) == names:
        print("cached", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **extract(names, img_path, a.model, a.weights, device, a.batch))
    print("saved", out)


if __name__ == "__main__":
    main()
