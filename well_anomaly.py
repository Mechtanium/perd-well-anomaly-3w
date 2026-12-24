r"""Unsupervised anomaly detection on offshore well sensors, after Nisanur Erdal's 3W notebooks.

The module holds the method of the notebooks in plain functions, importable without PERD.

- ``build_features`` turns the three sensors PCK, GLCK and TPT into the 17 window features of the notebook ``2_feature_engineering_preprocessing``.
- ``Detectors`` fits the four detectors of the notebook ``3_anomaly_detection_baseline`` on normal operation and scores new rows. The detectors are a z-score rule, an isolation forest, a local outlier factor and a PCA reconstruction error.
- ``reproduce_original`` repeats the metrics of that notebook on its stored feature table.
- ``evaluate`` scores the detectors against the expert labels of real 3W instances, with whole instances held out.

The z-score rule flags a row when any standardized feature exceeds a limit.

.. math::

    z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}, \qquad \text{flag}_i = \max_j |z_{ij}| > 3

where:

- :math:`x_{ij}` is feature :math:`j` of row :math:`i`
- :math:`\mu_j` and :math:`\sigma_j` are the mean and the standard deviation of feature :math:`j` in the fitting data
"""

from __future__ import annotations

import gzip
import io
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent
ORIGINAL_FEATURES = ROOT / "data" / "processed" / "features_clean.csv"
SAMPLE = ROOT / "data" / "3w_sample" / "wells_1_6_10s.csv.gz"

SENSORS = ("pck", "glck", "tpt")
FEATURES = (
    "pck", "glck", "tpt", "pck_lag1", "pck_rm30", "pck_rsd30", "pck_rskew30", "pck_rkurt30", "pck_slope3",
    "glck_diff1", "glck_rm5", "tpt_lag5", "tpt_lag10", "tpt_lag20", "tpt_rm120", "pck_glck_diff", "pck_tpt_diff",
)
DETECTORS = ("zscore", "iforest", "lof", "pca")
NAMES = {
    "zscore": "Z-score",
    "iforest": "Isolation forest",
    "lof": "Local outlier factor",
    "pca": "PCA reconstruction",
    "raw_zscore": "Benchmark, raw z-score",
    "flag_all": "Benchmark, flag all rows",
}
CONTAMINATION = 0.015
Z_LIMIT = 3.0
PCA_COMPONENTS = 5
LOF_NEIGHBOURS = 20
TREES = 100
#: Published metrics of the notebook 3_anomaly_detection_baseline, against its pseudo labels.
PUBLISHED = {
    "iforest": {"f1": 0.5409, "precision": 1.0, "recall": 0.3707},
    "lof": {"f1": 0.5409, "precision": 1.0, "recall": 0.3707},
    "pca": {"f1": 0.5394, "precision": 1.0, "recall": 0.3693},
    "zscore": {"f1": 0.2582, "precision": 0.2649, "recall": 0.2517},
}
MAX_ROWS = 500_000
#: The bundled instance of the first run of ``detect``, an abrupt increase of BSW in WELL-00001 that starts at row 4401.
EXAMPLE_INSTANCE = "WELL-00001_20140124083303"
EXAMPLE_FIT_ROWS = 3000


# ------------------------------------------------------------------- features
def build_features(sensors, bounds: dict | None = None):
    """The 17 window features of the original notebook, from a frame with the columns pck, glck and tpt.

    Readings are forward and backward filled and clipped to ``bounds``, a mapping from sensor to (low, high). Without ``bounds`` the 1st and 99th percentiles of ``sensors`` serve, as in the notebook. Window lengths count rows. Rows with more than 10 % missing features are dropped, as in the notebook, and the remaining gaps are filled with the column median of the frame.

    Returns the feature frame and the bounds used.
    """
    import pandas as pd

    clean = sensors[list(SENSORS)].astype(float).ffill().bfill()
    if bounds is None:
        bounds = {name: tuple(float(v) for v in clean[name].quantile([0.01, 0.99])) for name in SENSORS}
    for name in SENSORS:
        clean[name] = clean[name].clip(*bounds[name])
    f = clean.copy()
    pck, glck, tpt = clean["pck"], clean["glck"], clean["tpt"]
    roll = pck.rolling(window=30, min_periods=5)
    f["pck_lag1"] = pck.shift(1)
    f["pck_rm30"] = roll.mean()
    f["pck_rsd30"] = roll.std()
    f["pck_rskew30"] = roll.skew()
    f["pck_rkurt30"] = roll.kurt()
    f["pck_slope3"] = pck.diff(periods=3) / 3.0
    f["glck_diff1"] = glck.diff()
    f["glck_rm5"] = glck.rolling(window=5, min_periods=1).mean()
    f["tpt_lag5"] = tpt.shift(5)
    f["tpt_lag10"] = tpt.shift(10)
    f["tpt_lag20"] = tpt.shift(20)
    f["tpt_rm120"] = tpt.rolling(window=120, min_periods=5).mean()
    f["pck_glck_diff"] = pck - glck
    f["pck_tpt_diff"] = pck - tpt
    f = f[list(FEATURES)]
    f = f.dropna(thresh=int(f.shape[1] * 0.90))
    f = f.fillna(f.median()).fillna(0.0)
    return pd.DataFrame(f), bounds


# ------------------------------------------------------------------ detectors
@dataclass
class Detectors:
    """The four detectors of the notebook, fitted on one set of rows and applied to others.

    The thresholds of the isolation forest, the local outlier factor and the PCA error flag the top 1.5 % of the fitting rows, as the contamination rate of the notebook does. The z-score rule flags a row with any standardized feature beyond 3.
    """

    seed: int = 42
    contamination: float = CONTAMINATION
    mean: np.ndarray = field(default=None, repr=False)
    scale: np.ndarray = field(default=None, repr=False)
    models: dict = field(default_factory=dict, repr=False)
    limits: dict = field(default_factory=dict)

    def fit(self, features: np.ndarray, which: tuple = DETECTORS) -> "Detectors":
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor

        x = np.asarray(features, dtype=float)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        z = self._standard(x)
        q = 100 * (1 - self.contamination)
        self.limits["zscore"] = Z_LIMIT
        if "iforest" in which:
            model = IsolationForest(n_estimators=TREES, contamination=self.contamination, random_state=self.seed)
            self.models["iforest"] = model.fit(z)
            self.limits["iforest"] = float(np.percentile(-model.score_samples(z), q))
        if "lof" in which:
            model = LocalOutlierFactor(n_neighbors=LOF_NEIGHBOURS, novelty=True, contamination=self.contamination)
            self.models["lof"] = model.fit(z)
            self.limits["lof"] = float(np.percentile(-model.negative_outlier_factor_, q))
        if "pca" in which:
            model = PCA(n_components=min(PCA_COMPONENTS, z.shape[1]))
            self.models["pca"] = model.fit(z)
            self.limits["pca"] = float(np.percentile(self._pca_error(z), q))
        return self

    def _standard(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.mean) / self.scale

    def _pca_error(self, z: np.ndarray) -> np.ndarray:
        model = self.models["pca"]
        return np.mean((z - model.inverse_transform(model.transform(z))) ** 2, axis=1)

    def scores(self, features: np.ndarray) -> dict[str, np.ndarray]:
        """Anomaly scores per detector, larger for more unusual rows."""
        z = self._standard(features)
        out = {"zscore": np.abs(z).max(axis=1)}
        if "iforest" in self.models:
            out["iforest"] = -self.models["iforest"].score_samples(z)
        if "lof" in self.models:
            out["lof"] = -self.models["lof"].score_samples(z)
        if "pca" in self.models:
            out["pca"] = self._pca_error(z)
        return out

    def flags(self, features: np.ndarray) -> dict[str, np.ndarray]:
        """Alarms per detector, 1 for an anomaly and 0 for normal."""
        return {name: (s > self.limits[name]).astype(int) for name, s in self.scores(features).items()}


# --------------------------------------------------------------------- metrics
def binary_metrics(truth, predicted) -> dict[str, float]:
    """Precision, recall and F1 of the anomaly class, 0 where undefined."""
    truth = np.asarray(truth, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    tp = float(np.sum(truth & predicted))
    precision = tp / predicted.sum() if predicted.sum() else 0.0
    recall = tp / truth.sum() if truth.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def roc_auc(truth, score) -> float:
    """Area under the ROC curve, the chance that an anomalous row outscores a normal one."""
    from scipy.stats import rankdata

    truth = np.asarray(truth, dtype=bool)
    positives, negatives = truth.sum(), (~truth).sum()
    if not positives or not negatives:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[truth].sum() - positives * (positives + 1) / 2) / (positives * negatives))


# ------------------------------------------------------------- reproduction
def read_original_features(text: str = ""):
    """The stored feature table of the original, or a table in the same layout given as CSV text."""
    import pandas as pd

    source = io.StringIO(text) if text.strip() else ORIGINAL_FEATURES
    frame = pd.read_csv(source)
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise ValueError(f"The feature table has no column {', '.join(missing)}. Use the layout of data/processed/features_clean.csv.")
    return frame.dropna()[list(FEATURES)]


def reproduce_original(text: str = "") -> dict:
    """Repeat the model metrics of the notebook 3_anomaly_detection_baseline on its feature table.

    The detectors are fitted and scored on the same rows, and their union serves as pseudo labels, as in the notebook. The isolation forest, the local outlier factor and the PCA error are part of those labels, so their precision of 1 is built in and their scores say nothing about real faults.
    """
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler

    x = StandardScaler().fit_transform(read_original_features(text).to_numpy())
    c = CONTAMINATION
    flags = {
        "iforest": (IsolationForest(contamination=c, random_state=42, n_estimators=TREES).fit_predict(x) == -1),
        "lof": (LocalOutlierFactor(n_neighbors=LOF_NEIGHBOURS, contamination=c).fit_predict(x) == -1),
    }
    pca = PCA(n_components=PCA_COMPONENTS).fit(x)
    error = np.mean((x - pca.inverse_transform(pca.transform(x))) ** 2, axis=1)
    flags["pca"] = error > np.sort(error)[int(len(x) * (1 - c))]
    flags["zscore"] = (np.abs(x) > Z_LIMIT).any(axis=1)
    pseudo = flags["iforest"] | flags["lof"] | flags["pca"]
    result = {"rows": int(len(x)), "pseudo_anomalies": int(pseudo.sum()), "detectors": {}}
    for name in DETECTORS:
        m = {k: round(v, 4) for k, v in binary_metrics(pseudo, flags[name]).items()}
        result["detectors"][name] = {**m, "alarms": int(flags[name].sum()), "published": PUBLISHED[name]}
    return result


# -------------------------------------------------------------- 3W instances
def read_sample():
    """The bundled sample of real 3W instances of wells WELL-00001 and WELL-00006, at 10 s steps, as a fresh copy."""
    return _sample().copy()


@lru_cache(maxsize=1)
def _sample():
    import pandas as pd

    with gzip.open(SAMPLE, "rt") as handle:
        return pd.read_csv(handle)


def read_instances(text: str = ""):
    """Labelled instances as a frame, from CSV text or from the bundled sample.

    The CSV text needs the columns instance, well, pck, glck, tpt and class. The class is 0 for normal operation and any other integer for a fault or its transient, as in the 3W Dataset.
    """
    import pandas as pd

    if not text.strip():
        return read_sample()
    try:
        frame = pd.read_csv(io.StringIO(text))
    except Exception as error:
        raise ValueError(f"The instance table does not parse as CSV ({error}).") from None
    need = ("instance", "well", *SENSORS, "class")
    missing = [name for name in need if name not in frame.columns]
    if missing:
        raise ValueError(f"The instance table has no column {', '.join(missing)}. It needs {', '.join(need)}.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"The instance table has {len(frame)} rows, more than {MAX_ROWS}. Resample it to longer steps.")
    frame["class"] = pd.to_numeric(frame["class"], errors="coerce")
    frame = frame.dropna(subset=["class"])
    frame["class"] = frame["class"].astype(int)
    if "event_type" not in frame.columns:
        frame["event_type"] = frame.groupby("instance")["class"].transform(lambda c: int(c.max() % 100))
    return frame


@dataclass
class Split:
    """Instances of one well, divided into fitting and held-out sets."""

    well: str
    fit: list
    test: list


def split_instances(frame, fit_normal: int) -> list[Split]:
    """Per well, the earliest ``fit_normal`` normal instances fit the detectors and all other instances test them.

    Whole instances stay on one side, so no window of a test event shapes the detectors.
    """
    splits = []
    for well, rows in frame.groupby("well", sort=True):
        kinds = rows.groupby("instance", sort=True)["event_type"].first()
        normal = [name for name, kind in kinds.items() if kind == 0]
        if len(normal) <= fit_normal:
            continue
        fit = normal[:fit_normal]
        test = [name for name in kinds.index if name not in fit]
        splits.append(Split(str(well), fit, test))
    if not splits:
        raise ValueError(f"No well has more than {fit_normal} normal instances. Lower fit_normal or add normal instances.")
    return splits


def _instance_features(frame, names: list, bounds: dict | None):
    """Features of several instances, built one instance at a time, with their labels and the kept row positions per instance."""
    import pandas as pd

    parts, labels, kept = [], [], []
    for name in names:
        rows = frame[frame["instance"] == name].reset_index(drop=True)
        feats, _ = build_features(rows, bounds)
        parts.append(feats)
        labels.append(rows.loc[feats.index, "class"].to_numpy() != 0)
        kept.append(feats.index.to_numpy())
    return pd.concat(parts, ignore_index=True), np.concatenate(labels), kept


def _raw_sensors(frame, names: list, keep) -> np.ndarray:
    """Unclipped, filled sensor readings of several instances, limited to the rows in ``keep`` when given."""
    parts = []
    for i, name in enumerate(names):
        rows = frame[frame["instance"] == name].reset_index(drop=True)
        values = rows[list(SENSORS)].astype(float).ffill().bfill()
        if keep is not None:
            values = values.loc[keep[i]]
        parts.append(values.to_numpy())
    return np.concatenate(parts)


def evaluate(text: str = "", fit_normal: int = 6, seeds: tuple = (0, 1, 2), scoring: str = "held_out") -> Iterator[dict]:
    """Score the detectors against expert labels, and yield progress and results as dictionaries.

    With ``scoring`` "held_out" the clipping bounds, the scaling and the detectors come from the fitting instances of a well, and the scores cover its other instances. With "original" they come from all instances of the well and the scores cover the same rows, as in the notebook, but against the expert labels instead of pseudo labels.

    The benchmarks are a z-score rule on the three raw sensors and an alarm on all rows.
    """
    if scoring not in ("held_out", "original"):
        raise ValueError(f"scoring must be 'held_out' or 'original', not {scoring!r}.")
    frame = read_instances(text)
    splits = split_instances(frame, fit_normal)
    pooled: dict[tuple, list] = {}
    truth_all = []
    for split in splits:
        fit_names = split.fit if scoring == "held_out" else split.fit + split.test
        fit_rows = frame[frame["instance"].isin(fit_names)]
        _, bounds = build_features(fit_rows)
        fit_x, _, _ = _instance_features(frame, fit_names, bounds)
        test_x, truth, owners_index = _instance_features(frame, split.test, bounds)
        truth_all.append(truth)
        yield {"kind": "split", "well": split.well, "fit": len(split.fit), "test": len(split.test), "rows": int(len(test_x)), "anomalous": float(truth.mean())}
        raw_fit = _raw_sensors(frame, fit_names, None)
        raw_test = _raw_sensors(frame, split.test, owners_index)
        raw = Detectors().fit(raw_fit, which=())
        pooled.setdefault(("raw_zscore", 0), []).append((raw.flags(raw_test)["zscore"], raw.scores(raw_test)["zscore"]))
        pooled.setdefault(("flag_all", 0), []).append((np.ones(len(test_x), dtype=int), np.zeros(len(test_x))))
        for seed in seeds:
            det = Detectors(seed=seed).fit(fit_x.to_numpy())
            flags, scores = det.flags(test_x.to_numpy()), det.scores(test_x.to_numpy())
            for name in DETECTORS:
                if name != "iforest" and seed != seeds[0]:
                    continue
                pooled.setdefault((name, seed), []).append((flags[name], scores[name]))
            yield {"kind": "seed", "well": split.well, "seed": int(seed)}
    truth = np.concatenate(truth_all)
    for (name, seed), parts in pooled.items():
        flag = np.concatenate([p[0] for p in parts])
        score = np.concatenate([p[1] for p in parts])
        m = binary_metrics(truth, flag)
        yield {"kind": "score", "detector": name, "seed": int(seed), **m, "auc": roc_auc(truth, score), "alarm_rate": float(flag.mean()), "false_alarm_rate": float(flag[~truth].mean()), "rows": int(len(truth)), "anomalous": float(truth.mean())}


def summarize(rows: list[dict]) -> dict:
    """Ranges over seeds per detector, from the score rows of ``evaluate``."""
    out: dict[str, dict] = {}
    for row in rows:
        if row.get("kind") != "score":
            continue
        entry = out.setdefault(row["detector"], {})
        for key in ("precision", "recall", "f1", "auc", "alarm_rate", "false_alarm_rate"):
            low, high = entry.get(key, (row[key], row[key]))
            entry[key] = (min(low, row[key]), max(high, row[key]))
    return out


# ------------------------------------------------------------------ detection
def read_sensors(text: str):
    """A sensor table from CSV text with the columns pck, glck and tpt, and optionally timestamp."""
    import pandas as pd

    if not text.strip():
        raise ValueError("The sensor table is empty. Give CSV text with the columns pck, glck and tpt.")
    try:
        frame = pd.read_csv(io.StringIO(text))
    except Exception as error:
        raise ValueError(f"The sensor table does not parse as CSV ({error}).") from None
    missing = [name for name in SENSORS if name not in frame.columns]
    if missing:
        raise ValueError(f"The sensor table has no column {', '.join(missing)}. It needs pck, glck and tpt.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"The sensor table has {len(frame)} rows, more than {MAX_ROWS}. Resample it to longer steps.")
    for name in SENSORS:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if frame[list(SENSORS)].isna().all().any():
        raise ValueError("A sensor column holds no numbers. Check the column contents.")
    return frame.reset_index(drop=True)


def detect(text: str, fit_rows: int, seed: int = 42) -> tuple[list[dict], dict]:
    """Fit the detectors on the first ``fit_rows`` rows of a sensor table, taken as normal, and score all rows.

    Returns one dictionary per scored row and the thresholds.
    """
    frame = read_sensors(text)
    if not 200 <= fit_rows <= len(frame) - 1:
        raise ValueError(f"fit_rows must lie between 200 and {len(frame) - 1} for this table, not {fit_rows}.")
    _, bounds = build_features(frame.iloc[:fit_rows])
    feats, _ = build_features(frame, bounds)
    fit_part = feats[feats.index < fit_rows]
    if len(fit_part) < 100:
        raise ValueError("Fewer than 100 fitting rows survive the feature step. Raise fit_rows.")
    det = Detectors(seed=seed).fit(fit_part.to_numpy())
    scores, flags = det.scores(feats.to_numpy()), det.flags(feats.to_numpy())
    stamps = frame["timestamp"].astype(str) if "timestamp" in frame.columns else frame.index.to_series().astype(str)
    rows = []
    for position, index in enumerate(feats.index):
        rows.append({
            "row": int(index),
            "timestamp": str(stamps.iloc[index]),
            "part": "fit" if index < fit_rows else "scored",
            "pck": float(frame["pck"].iloc[index]),
            **{f"{name}_score": float(scores[name][position]) for name in DETECTORS},
            **{f"{name}_flag": int(flags[name][position]) for name in DETECTORS},
            "label": int(frame["class"].iloc[index]) if "class" in frame.columns and not np.isnan(frame["class"].iloc[index]) else -1,
        })
    return rows, det.limits


def instance_csv(name: str) -> str:
    """One bundled 3W instance as CSV text, with the columns timestamp, pck, glck, tpt and class."""
    frame = read_sample()
    names = sorted(frame["instance"].unique())
    if name not in names:
        raise ValueError(f"{name!r} is not a bundled instance. Choose one of {', '.join(names)}.")
    rows = frame[frame["instance"] == name][["timestamp", *SENSORS, "class"]]
    return rows.to_csv(index=False)


def instance_list() -> list[dict]:
    """The bundled instances with their well, event type, length and share of anomalous rows."""
    frame = read_sample()
    out = []
    for name, rows in frame.groupby("instance", sort=True):
        out.append({"instance": name, "well": rows["well"].iloc[0], "event_type": int(rows["event_type"].iloc[0]), "rows": int(len(rows)), "anomalous": float((rows["class"] != 0).mean())})
    return out


def dumps(value) -> str:
    return json.dumps(value, indent=1, default=float)


class Monitor:
    """Live scoring of readings that arrive one at a time.

    The first ``fit_rows`` readings are taken as normal operation and fit the detectors. Later readings are scored from the window features of the latest 130 readings.
    """

    TAIL = 130

    def __init__(self, fit_rows: int, seed: int = 42):
        if not 200 <= fit_rows <= MAX_ROWS:
            raise ValueError(f"fit_rows must lie between 200 and {MAX_ROWS}, not {fit_rows}.")
        self.fit_rows = fit_rows
        self.seed = seed
        self.readings: list[tuple[float, float, float]] = []
        self.detectors: Detectors | None = None
        self.bounds: dict | None = None

    def push(self, pck: float, glck: float, tpt: float) -> dict | None:
        """Add one reading. Returns its scores and alarms, or None while the detectors are still fitting."""
        import pandas as pd

        values = (float(pck), float(glck), float(tpt))
        if not all(np.isfinite(values)):
            raise ValueError(f"Reading {len(self.readings) + 1} holds a value that is not a finite number.")
        self.readings.append(values)
        if self.detectors is None:
            if len(self.readings) < self.fit_rows:
                return None
            frame = pd.DataFrame(self.readings, columns=list(SENSORS))
            feats, self.bounds = build_features(frame)
            self.detectors = Detectors(seed=self.seed).fit(feats.to_numpy())
            del self.readings[: -self.TAIL]
            return None
        del self.readings[: -self.TAIL]
        frame = pd.DataFrame(self.readings, columns=list(SENSORS))
        feats, _ = build_features(frame, self.bounds)
        last = feats.to_numpy()[-1:]
        scores = {k: float(v[0]) for k, v in self.detectors.scores(last).items()}
        flags = {k: int(v[0]) for k, v in self.detectors.flags(last).items()}
        return {"scores": scores, "flags": flags}


def alarm_summary(readings: list, fit_rows: int, seed: int = 42) -> dict:
    """Alarm counts and the first alarm per detector for a whole record of (pck, glck, tpt) readings.

    The first ``fit_rows`` readings fit the detectors, as in ``detect``.
    """
    import pandas as pd

    if len(readings) <= fit_rows:
        raise ValueError(f"The stream holds {len(readings)} readings, but fit_rows is {fit_rows}. Send more readings or lower fit_rows.")
    text = pd.DataFrame(readings, columns=list(SENSORS)).to_csv(index=False)
    rows, limits = detect(text, fit_rows, seed)
    scored = [r for r in rows if r["part"] == "scored"]
    out = {"readings": len(readings), "fit_rows": fit_rows, "scored_rows": len(scored), "limits": limits, "detectors": {}}
    for name in DETECTORS:
        hits = [r["row"] for r in scored if r[f"{name}_flag"]]
        out["detectors"][name] = {"alarms": len(hits), "alarm_rate": len(hits) / len(scored) if scored else 0.0, "first_alarm_row": hits[0] if hits else -1}
    return out
