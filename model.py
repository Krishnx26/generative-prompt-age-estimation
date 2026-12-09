"""Level-1 regressors + non-negative stacking blend; nested CV report and final submission.

usage:
  python model.py --data data --feats feats --cv            # nested 5-fold CV ablation table
  python model.py --data data --feats feats --out submission  # fit on all training images, write CSVs
  add --face to include the InsightFace experiment (needs feats/face.npz from extract_face.py)

All regression happens in log-age space: an error of 3 years matters more at age 7 than at age 85,
and log-space residuals are closer to homoscedastic.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import data

warnings.filterwarnings("ignore")


def l2(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def zero_shot(c):
    """Expected age under CLIP's softmax over the prompts 'a photo of a {age} year old person' (ages 1..110)."""
    img = l2(c["img"].mean(1))
    lg = c["logit_scale"] * img @ c["text"].T
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p @ c["text_ages"]


class Models:
    """Each level-1 model is a function run(train_idx, pred_idx) -> log-age predictions."""

    def __init__(self, y, clips, face=None):
        self.y = y
        self.base = {}
        for k, c in clips.items():
            self.base[f"{k}_svr_views"] = self.svr_views(c)
            self.base[f"{k}_ridge_views"] = self.ridge_views(c)
            self.base[f"{k}_zeroshot"] = self.fixed(zero_shot(c))
        if face is not None:
            self.base["face_svr"] = self.face_svr(face)
            self.base["insightface_age"] = self.fixed(face["age"])
        self.names = list(self.base)

    def svr_views(self, c, C=10, gamma=1.0, eps=0.03):
        """RBF-SVR on unit-norm CLIP vectors; every view is a training sample, prediction = mean over views."""
        V = l2(c["img"]); nv = V.shape[1]; y = self.y
        def run(a, b):
            m = SVR(C=C, epsilon=eps, gamma=gamma).fit(V[a].reshape(-1, V.shape[-1]), np.repeat(np.log(y[a]), nv))
            return m.predict(V[b].reshape(-1, V.shape[-1])).reshape(len(b), nv).mean(1)
        return run

    def ridge_views(self, c, alpha=100):
        V = l2(c["img"]); nv = V.shape[1]; y = self.y
        def run(a, b):
            m = make_pipeline(StandardScaler(), Ridge(alpha=alpha * nv)).fit(
                V[a].reshape(-1, V.shape[-1]), np.repeat(np.log(y[a]), nv))
            return m.predict(V[b].reshape(-1, V.shape[-1])).reshape(len(b), nv).mean(1)
        return run

    def face_svr(self, face):
        X = np.c_[face["age"], face["gender"], face["box"], face["emb"]]; y = self.y
        def run(a, b):
            return make_pipeline(StandardScaler(), SVR(C=3, epsilon=0.05)).fit(X[a], np.log(y[a])).predict(X[b])
        return run

    @staticmethod
    def fixed(v):
        lv = np.log(np.clip(v, 1, None))
        return lambda a, b: lv[b]

    def oof(self, idx, seed):
        """Out-of-fold level-1 predictions on idx (inner 5-fold CV)."""
        out = np.zeros((len(idx), len(self.base)))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=100 + seed).split(idx, self.y[idx]):
            for j, f in enumerate(self.base.values()):
                out[b, j] = f(idx[a], idx[b])
        return out

    def predict_all(self, a, b):
        return np.c_[[self.base[n](a, b) for n in self.names]].T


def blend_fit(P, t):
    """Non-negative weights + free intercept, least squares in log space."""
    A = np.c_[P, np.ones(len(P)), -np.ones(len(P))]
    w, _ = nnls(A, t)
    return np.r_[w[:-2], w[-2] - w[-1]]


def blend_pred(w, P):
    return P @ w[:-1] + w[-1]


def snap(p, ages):
    return ages[np.abs(p[:, None] - ages).argmin(1)]


def nested_cv(M, y, ages, reps):
    N = len(y)
    scores = {n: [] for n in M.names}
    for k in ["BLEND", "BLEND + snap"]:
        scores[k] = []
    rmse = {"BLEND": [], "BLEND + snap": []}
    exact, W = [], []
    for r in range(reps):
        indiv = {n: np.zeros(N) for n in M.names}
        pb = np.zeros(N)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(np.zeros(N), y):
            w = blend_fit(M.oof(a, r), np.log(y[a]))   # blend weights learned only on the outer-train part
            W.append(w)
            P = M.predict_all(a, b)
            for j, n in enumerate(M.names):
                indiv[n][b] = np.exp(P[:, j])
            pb[b] = np.exp(blend_pred(w, P))
        for n in M.names:
            scores[n].append(np.abs(indiv[n] - y).mean())
        s = snap(pb, ages)
        scores["BLEND"].append(np.abs(pb - y).mean()); rmse["BLEND"].append(np.sqrt(((pb - y) ** 2).mean()))
        scores["BLEND + snap"].append(np.abs(s - y).mean()); rmse["BLEND + snap"].append(np.sqrt(((s - y) ** 2).mean()))
        exact.append((s == y).mean())
        print(f"  repeat {r + 1}/{reps} done", flush=True)
    lines = [f"Nested 5-fold CV, {reps} repeats, {N} training images", "",
             f"{'model':24s} {'MAE':>6s} {'RMSE':>6s}", "-" * 38]
    for n, v in scores.items():
        lines.append(f"{n:24s} {np.mean(v):6.2f} " + (f"{np.mean(rmse[n]):6.2f}" if n in rmse else ""))
    lines += ["", f"exact match after snapping: {np.mean(exact):.1%}",
              "mean blend weights: " + ", ".join(f"{n}={w:.3f}" for n, w in zip(M.names + ["intercept"], np.mean(W, 0)))]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--feats", default="feats")
    ap.add_argument("--backbones", nargs="+", default=["b16", "l14"])
    ap.add_argument("--face", action="store_true", help="add the InsightFace experiment models")
    ap.add_argument("--cv", action="store_true", help="print the nested-CV ablation table")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", help="folder for submission.csv / submission_continuous.csv")
    a = ap.parse_args()

    train, test, _ = data.load(a.data)
    names = data.all_names(train, test)
    y = train.Age.values.astype(float)
    ages = np.array(sorted(train.Age.unique()))          # the 26 ages used in the prompts
    clips = {k: dict(np.load(Path(a.feats) / f"clip_{k}.npz")) for k in a.backbones}
    face = dict(np.load(Path(a.feats) / "face.npz")) if a.face else None
    for f in list(clips.values()) + ([face] if face else []):
        assert list(f["names"]) == names, "feature file row order does not match the CSVs - re-extract"
    M = Models(y, clips, face)

    if a.cv:
        print(nested_cv(M, y, ages, a.reps))

    if a.out:
        N = len(y)
        tr_idx, te_idx = np.arange(N), np.arange(N, N + len(test))
        w = np.mean([blend_fit(M.oof(tr_idx, s), np.log(y)) for s in range(5)], 0)
        print("blend weights:", dict(zip(M.names + ["intercept"], np.round(w, 3))))
        pred = np.exp(blend_pred(w, M.predict_all(tr_idx, te_idx)))
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        sub = pd.DataFrame({"Image": test.Image, "Age": snap(pred, ages).astype(int)})
        assert len(sub) == len(test) and sub.Age.notna().all()
        sub.to_csv(out / "submission.csv", index=False)
        pd.DataFrame({"Image": test.Image, "Age": np.rint(pred).astype(int)}).to_csv(
            out / "submission_continuous.csv", index=False)
        print(f"wrote {out / 'submission.csv'} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
