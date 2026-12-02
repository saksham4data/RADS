"""Build the official ACCIDENT benchmark split files and cross-validation folds (P2.2).

This is a NEW P2.2 tool. It does not touch the legacy scripts/create_splits.py or
the legacy data/splits/*.csv (p02_binary, p02_test, picek_heldout_v2, tudat_v2).

It reads the official per-clip metadata (data/raw/picekl/metadata-real.csv) and its
official split columns split_in_distribution and split_geo_aware, derives a
source-video ID per clip, and writes:

  data/splits/accident_iid_train.csv     (split_in_distribution == train)
  data/splits/accident_iid_test.csv      (split_in_distribution == test)
  data/splits/accident_ood_train.csv     (split_geo_aware        == train)
  data/splits/accident_ood_test.csv      (split_geo_aware        == test)
  data/splits/accident_zeroshot_test.csv (all 2027 real clips)
  data/splits/accident_cv_folds.csv      (fold per clip for both train splits)

Inside each train split it assigns 5 cross-validation folds grouped by source_id
and stratified by collision type with sklearn.StratifiedGroupKFold.

Source-video ID rule (also documented in data/splits/README.md): take the file
name without the .mp4 extension and strip the final _<digits> clip-index suffix;
everything before it is the source_id. The youtube_id itself may contain '-' and
'_' (e.g. YQxqeP2Q_-M_00.mp4 -> source YQxqeP2Q_-M).

Random seed is fixed and recorded (SEED below).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 20261202
N_FOLDS = 5

# Clip-index suffix: a final _<digits> at the end of the stem.
_CLIP_SUFFIX = re.compile(r"_\d+$")


def derive_source_id(path: str) -> str:
    """Strip the final _<digits> clip-index suffix from a clip file name.

    Example: 'real_videos/YQxqeP2Q_-M_00.mp4' -> 'YQxqeP2Q_-M'.
    """
    name = path.split("/")[-1]
    stem = name[:-4] if name.lower().endswith(".mp4") else name
    return _CLIP_SUFFIX.sub("", stem)


def assign_folds(train: pd.DataFrame, seed: int = SEED, n_folds: int = N_FOLDS) -> pd.Series:
    """Return a fold index (0..n_folds-1) per row, grouped by source_id,
    stratified by collision type. No source_id crosses folds."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    import numpy as np

    fold = np.full(len(train), -1, dtype="int64")
    for k, (_, val_idx) in enumerate(
        sgkf.split(train, y=train["type"], groups=train["source_id"])
    ):
        fold[val_idx] = k
    if (fold < 0).any():
        raise RuntimeError("some rows were not assigned a fold")
    return pd.Series(fold, index=train.index, dtype="int64")


def build(meta_path: Path, out_dir: Path) -> dict:
    df = pd.read_csv(meta_path)
    df["source_id"] = df["path"].apply(derive_source_id)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Column order: identity first, then the official per-clip columns kept for
    # downstream use (labels, grouping attributes). Every metadata column is kept
    # so the split files are self-contained and fully traceable to the source row.
    lead = ["path", "source_id", "type"]
    rest = [c for c in df.columns if c not in lead]

    def order(frame: pd.DataFrame, with_fold: bool) -> pd.DataFrame:
        cols = lead + (["fold"] if with_fold else []) + rest
        return frame[cols]

    summary: dict = {"seed": SEED, "n_folds": N_FOLDS}
    fold_records = []

    protocols = {
        "iid": ("split_in_distribution", "accident_iid_train.csv", "accident_iid_test.csv"),
        "ood": ("split_geo_aware", "accident_ood_train.csv", "accident_ood_test.csv"),
    }

    for proto, (col, train_file, test_file) in protocols.items():
        train = df[df[col] == "train"].copy()
        test = df[df[col] == "test"].copy()

        train = train.sort_values("path").reset_index(drop=True)
        test = test.sort_values("path").reset_index(drop=True)

        train["fold"] = assign_folds(train)

        order(train, with_fold=True).to_csv(out_dir / train_file, index=False)
        order(test, with_fold=False).to_csv(out_dir / test_file, index=False)

        summary[proto] = {
            "train": len(train),
            "test": len(test),
            "train_sources": int(train["source_id"].nunique()),
            "test_sources": int(test["source_id"].nunique()),
            "fold_sizes": train["fold"].value_counts().sort_index().to_dict(),
        }

        f = train[["path", "source_id", "type", "fold"]].copy()
        f.insert(0, "protocol", proto)
        fold_records.append(f)

    # Zero-shot test = all 2027 real clips (zero-shot trains on synthetic only;
    # there is no separate real train file for zero-shot).
    zs = df.sort_values("path").reset_index(drop=True)
    order(zs, with_fold=False).to_csv(out_dir / "accident_zeroshot_test.csv", index=False)
    summary["zeroshot_test"] = len(zs)

    folds = pd.concat(fold_records, ignore_index=True)
    folds.to_csv(out_dir / "accident_cv_folds.csv", index=False)

    # Official-split train/test source overlaps (property of the official columns,
    # reported, not altered).
    overlaps = {}
    for proto, (col, _, _) in protocols.items():
        g = df.groupby("source_id")[col].nunique()
        both = sorted(g[g > 1].index.tolist())
        overlaps[proto] = both
    summary["official_overlaps"] = overlaps

    summary["total_clips"] = len(df)
    summary["unique_sources"] = int(df["source_id"].nunique())
    vc = df["source_id"].value_counts()
    summary["sources_multi_clip"] = int((vc > 1).sum())
    summary["max_clips_per_source"] = int(vc.max())

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ACCIDENT splits and CV folds (P2.2)")
    ap.add_argument("--meta", default="data/raw/picekl/metadata-real.csv")
    ap.add_argument("--out", default="data/splits")
    args = ap.parse_args()

    summary = build(Path(args.meta), Path(args.out))
    import json

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
