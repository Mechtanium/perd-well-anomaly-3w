"""Tests of the method, without PERD."""

import numpy as np
import pandas as pd
import pytest

import well_anomaly as w


def synthetic(rows: int = 600, jump_at: int | None = None, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "pck": 1.6e6 + rng.normal(0, 2e4, rows),
        "glck": 1.56e6 + np.cumsum(rng.normal(0, 5, rows)),
        "tpt": 119 + rng.normal(0, 0.01, rows),
    })
    frame["class"] = 0
    if jump_at is not None:
        frame.loc[jump_at:, "pck"] += 6e5
        frame.loc[jump_at:, "class"] = 1
    return frame


def test_the_features_follow_the_notebook():
    feats, bounds = w.build_features(synthetic())
    assert list(feats.columns) == list(w.FEATURES)
    assert not feats.isna().any().any()
    assert set(bounds) == set(w.SENSORS)
    raw = synthetic()
    low, high = bounds["pck"]
    assert feats["pck"].min() >= low and feats["pck"].max() <= high
    clipped = raw["pck"].clip(low, high)
    assert feats.loc[40, "pck_rm30"] == pytest.approx(clipped.iloc[11:41].mean())
    assert feats.loc[40, "pck_lag1"] == pytest.approx(clipped.iloc[39])


def test_the_reproduction_matches_the_published_metrics():
    result = w.reproduce_original()
    assert result["rows"] == 17854
    for name, published in w.PUBLISHED.items():
        for key, value in published.items():
            assert result["detectors"][name][key] == pytest.approx(value, abs=1e-4)


def test_the_detectors_flag_a_clear_jump():
    feats, bounds = w.build_features(synthetic(jump_at=None))
    det = w.Detectors(seed=1).fit(feats.to_numpy())
    test, _ = w.build_features(synthetic(jump_at=100, seed=3), {k: (-1e300, 1e300) for k in w.SENSORS})
    flags = det.flags(test.to_numpy())
    assert flags["zscore"][150:].mean() > 0.9
    assert flags["pca"][150:].mean() > 0.9
    assert set(flags) == set(w.DETECTORS)


def test_the_thresholds_flag_about_the_contamination_rate_of_the_fitting_rows():
    feats, _ = w.build_features(synthetic(rows=2000))
    det = w.Detectors(seed=0).fit(feats.to_numpy())
    flags = det.flags(feats.to_numpy())
    for name in ("iforest", "lof", "pca"):
        assert flags[name].mean() == pytest.approx(w.CONTAMINATION, abs=0.01)


def test_metrics():
    m = w.binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert m == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert w.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert w.roc_auc([0, 1, 0, 1], [0.1, 0.1, 0.1, 0.1]) == 0.5
    assert w.binary_metrics([0, 0], [0, 0])["f1"] == 0.0


def test_the_split_keeps_instances_whole_and_fits_on_normal_ones():
    frame = w.read_sample()
    splits = w.split_instances(frame, 6)
    assert [s.well for s in splits] == ["WELL-00001", "WELL-00006"]
    kinds = frame.groupby("instance")["event_type"].first()
    for s in splits:
        assert len(s.fit) == 6 and all(kinds[name] == 0 for name in s.fit)
        assert not set(s.fit) & set(s.test)
        assert any(kinds[name] != 0 for name in s.test)
    with pytest.raises(ValueError, match="fit_normal"):
        w.split_instances(frame, 100)


def test_the_held_out_evaluation_on_a_small_table():
    rows = []
    for i in range(4):
        part = synthetic(rows=400, seed=i, jump_at=200 if i == 3 else None)
        part["instance"], part["well"] = f"A_{i}", "A"
        rows.append(part)
    text = pd.concat(rows).to_csv(index=False)
    out = list(w.evaluate(text, fit_normal=2, seeds=(0, 1)))
    scores = {(r["detector"], r["seed"]): r for r in out if r["kind"] == "score"}
    assert ("iforest", 1) in scores and ("pca", 1) not in scores
    assert scores[("flag_all", 0)]["recall"] == 1.0
    assert scores[("zscore", 0)]["auc"] > 0.8
    assert w.summarize(out)["iforest"]["f1"][0] <= w.summarize(out)["iforest"]["f1"][1]


def test_the_bundled_sample():
    listing = w.instance_list()
    assert len(listing) == 30
    assert {row["well"] for row in listing} == {"WELL-00001", "WELL-00006"}
    text = w.instance_csv(w.EXAMPLE_INSTANCE)
    assert text.splitlines()[0] == "timestamp,pck,glck,tpt,class"
    with pytest.raises(ValueError, match="not a bundled instance"):
        w.instance_csv("WELL-99999")


def test_detect_and_the_monitor_agree_on_their_inputs():
    frame = synthetic(rows=800, jump_at=600)
    rows, limits = w.detect(frame.to_csv(index=False), 400)
    assert set(limits) == set(w.DETECTORS)
    assert rows[-1]["part"] == "scored" and rows[0]["part"] == "fit"
    assert rows[-1]["label"] == 1 and rows[-1]["zscore_flag"] == 1
    monitor = w.Monitor(400)
    results = [monitor.push(*row) for row in frame[list(w.SENSORS)].itertuples(index=False)]
    assert all(r is None for r in results[:400]) and results[-1]["flags"]["zscore"] == 1


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: w.read_sensors(""), "empty"),
        (lambda: w.read_sensors("a,b\n1,2"), "no column"),
        (lambda: w.detect(synthetic().to_csv(index=False), 100), "fit_rows"),
        (lambda: w.read_instances("pck,glck\n1,2"), "no column"),
        (lambda: w.Monitor(10), "fit_rows"),
        (lambda: w.read_original_features("a\n1"), "no column"),
        (lambda: list(w.evaluate(scoring="best")), "scoring"),
    ],
)
def test_bad_inputs_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()
