# ACCIDENT official splits and cross-validation folds (P2.2)

Built by `scripts/build_accident_splits.py` from the official per-clip metadata
`data/raw/picekl/metadata-real.csv` and its two official split columns
`split_in_distribution` and `split_geo_aware`. `data/raw/` is read-only; nothing
here modifies it.

These are NEW P2.2 files. They are separate from, and do not replace, the legacy
splits `data/splits/p02_binary.csv`, `p02_test.csv`, `picek_heldout_v2.csv`,
`tudat_v2.csv` and the legacy builder `scripts/create_splits.py`, which belong to
the superseded clip-level work (decision D008) and are untouched.

Reproducibility: random seed `20261202`, 5 folds, `sklearn.model_selection.StratifiedGroupKFold`
(version 1.9.0), `pandas` 3.0.5, interpreter `.venv/Scripts/python.exe`. Built at
git commit `813e06db799627baefbb447262b5e26cc877f145` with a dirty working tree
(uncommitted P1/P2 work present; no file under `data/raw/` changed).

## Files

| File | Rows | Source |
|---|---|---|
| `accident_iid_train.csv` | 507 | `split_in_distribution == train` |
| `accident_iid_test.csv` | 1520 | `split_in_distribution == test` |
| `accident_ood_train.csv` | 454 | `split_geo_aware == train` |
| `accident_ood_test.csv` | 1573 | `split_geo_aware == test` |
| `accident_zeroshot_test.csv` | 2027 | all real clips |
| `accident_cv_folds.csv` | 961 | per-clip fold for both train splits (507 IID + 454 OOD) |

Each split CSV keeps every official per-clip column from the metadata (path, type,
rollover, accident_time, accident_frame, center_x/y, x1/y1/x2/y2, region,
scene_layout, weather, day_time, quality, no_frames, duration, height, width, and
the two official split columns), plus a derived `source_id` column, with `path`,
`source_id`, `type` moved to the front. Keeping all columns makes each split file
self-contained for downstream use (labelling in P2.4, EDA in P2.3, scoring in P4)
without re-joining to the metadata, while every value remains traceable to its
metadata row by `path`.

Train split files additionally carry a `fold` column (integer 0-4). The same
assignment is duplicated in `accident_cv_folds.csv` with columns
`protocol, path, source_id, type, fold` for convenience when folds are needed
without the full row.

### Zero-shot

The zero-shot protocol trains on synthetic clips only and tests on all 2027 real
clips. There is therefore no separate real train file for zero-shot;
`accident_zeroshot_test.csv` is the full real set and equals the metadata exactly.

## Source-video ID rule

Real clip file names look like `<youtube_id>_<NN>.mp4`, where `<NN>` is a
clip-index suffix and the `<youtube_id>` itself may contain `-` and `_`.

Rule: take the file name, drop the `.mp4` extension, and strip the final
`_<digits>` clip-index suffix. Everything before that suffix is the `source_id`.
Implemented as the regex `_\d+$` applied once to the stem
(`scripts/build_accident_splits.py:derive_source_id`).

Examples:

| File name | source_id |
|---|---|
| `Z4kg2Ev3vhk_00.mp4` | `Z4kg2Ev3vhk` |
| `YQxqeP2Q_-M_00.mp4` | `YQxqeP2Q_-M` |
| `OehnhIPFm4Q_04.mp4` | `OehnhIPFm4Q` |

All 2027 clip names end in `_<digits>`, so the rule applies to every clip. It
yields 1944 unique sources; 50 sources have more than one clip (maximum 6 clips
from one source).

Note: this rule is defined over the official clip file names. It differs from the
"about 1,789 distinct sources" estimate quoted in the strategy document (an
earlier, unverified figure); the number reported here, 1944, is what this
documented rule produces on the official metadata.

## Cross-validation folds

Inside each train split the 5 folds are produced with `StratifiedGroupKFold`
(`shuffle=True`, `random_state=20261202`), grouped by `source_id` and stratified by
collision `type`. Consequences, verified by `tests/test_accident_splits.py`:

- No `source_id` appears in two folds (grouping is exact).
- The collision-type distribution is balanced across folds (stratification).

Fold sizes:

- IID train (507): 102, 101, 101, 102, 101.
- OOD train (454): 91, 90, 92, 91, 90.

## Source separation: official train/test overlaps

Grouping by `source_id` within each train split keeps every source whole across
folds. Between the official train and test splits, however, a few sources appear on
both sides. These are a property of the official split columns, which this task
must reproduce unchanged (`agents/DATA_DEV.md`: "Splits come from the official
columns ... Do not invent a different test set"). They are listed here, not
removed:

- IID (`split_in_distribution`): 3 sources have clips in both train and test:
  `OehnhIPFm4Q` (5 clips: 2 train, 3 test), `YueG1zLkV8o` (3 clips: 1 train, 2
  test), `kd7QwQqeJZQ` (3 clips: 2 train, 1 test).
- OOD (`split_geo_aware`): 1 source has clips in both train and test:
  `BLq2n48HYZc` (2 clips: 1 train, 1 test).

Explanation: each real clip is a separate accident event cut from a longer YouTube
source, so one source can contribute several independent accident clips (indices
`_00`, `_01`, ...). The IID split is assigned per clip (apparently at random), so
multi-clip sources can fall on both sides; the geo-aware split is by region and
keeps all but one source together. These overlaps are small (3 and 1 source
respectively) and are inherent to the published benchmark protocol. RADS does not
train or tune on any test split (`agents/COMMON.md` section 3), so the overlap
affects only comparability with the published numbers, which is why the official
columns are kept verbatim. Downstream code that needs strict source separation
across train/test (for example extra internal validation) should drop these
sources from the train side; the cross-validation folds themselves are already
fully source-separated.

## TAD / CADP overlap marking

The strategy notes that clips overlapping the TAD (14 videos) and CADP (218
videos) datasets are kept in the training splits only. The official per-clip
metadata (`metadata-real.csv`) contains no column identifying a clip's origin
dataset, and no auxiliary mapping file was found in the official code tree
(`data/external/ACCIDENT/`). Therefore TAD/CADP overlap could not be identified
from the available columns and is not marked per clip. This is recorded as a known
gap, not resolved here.
