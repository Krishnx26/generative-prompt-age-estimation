"""Locate the competition CSVs and images, whatever folder layout the zips were extracted into."""
import glob
import os
from pathlib import Path

import pandas as pd


def _find_csv(roots, *names):
    for r in roots:
        for n in names:
            hits = sorted(glob.glob(str(Path(r) / "**" / n), recursive=True))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{names} not found under {roots} - extract the competition zip into the data folder")


def load(data_dir):
    """Return (train_df, test_df, {image_name: path}).

    Expects the competition zip (images/, training.csv, test.csv) and the separate test-set zip
    to be extracted anywhere under ``data_dir``. Images are matched by file name.
    """
    roots = [Path(data_dir)]
    train = pd.read_csv(_find_csv(roots, "training.csv", "train.csv"), encoding="utf-8-sig")
    test = pd.read_csv(_find_csv(roots, "test.csv"), encoding="utf-8-sig")
    img_path = {}
    for r in roots:
        for p in sorted(glob.glob(str(r / "**" / "*.jp*g"), recursive=True)):
            img_path.setdefault(os.path.basename(p), p)
    missing = [f for f in list(train.Image) + list(test.Image) if f not in img_path]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing (e.g. {missing[:3]}). "
                                "Did you extract the test-set zip as well?")
    return train, test, img_path


def all_names(train, test):
    """Row order used for every feature file: training images, then test images."""
    return list(train.Image) + list(test.Image)
