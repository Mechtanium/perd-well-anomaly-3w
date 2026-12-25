"""Well anomaly detection on the 3W Dataset as a PERD workflow.

The operations serve the method of Nisanur Erdal's notebooks, which lives in ``well_anomaly.py``.

- ``reproduce`` repeats the published metrics of the original notebook.
- ``evaluate`` scores the four detectors against expert labels on held-out 3W instances, beside two benchmarks.
- ``detect`` fits the detectors on the start of a sensor record and scores the whole record.
- ``instance`` returns one bundled 3W instance as CSV text.
- ``summarize`` counts the alarms over a streamed record of readings.
- ``monitor`` scores readings live as they stream in.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamInput, WorkflowStreamOutput, workflow

import well_anomaly as w
from user_files import table_of


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


@workflow.unary
async def reproduce(table: str = "") -> str:
    """Repeat the model metrics of the original notebook 3_anomaly_detection_baseline.

    ``table`` is a feature table as CSV text in the layout of data/processed/features_clean.csv. Empty, it stands for that stored table, from one normal instance of WELL-00001. The answer is JSON text with the precision, recall and F1 of the four detectors against the pseudo labels of the notebook, the union of the alarms of the isolation forest, the local outlier factor and the PCA error, next to the published numbers.
    """
    result = await asyncio.to_thread(w.reproduce_original, table)
    return json.dumps(result)


def _evaluate(table: str, fit_normal: int, seeds: int, original_scoring: bool) -> Iterator[tuple]:
    scoring = "original" if original_scoring else "held_out"
    step = 0
    for row in w.evaluate(table, fit_normal=fit_normal, seeds=tuple(range(seeds)), scoring=scoring):
        if row["kind"] == "split":
            yield "split", str(row["well"]), int(row["test"]), float(row["rows"]), float(row["anomalous"]), float(row["fit"]), 0.0, 0.0, 0.0
        elif row["kind"] == "seed":
            step += 1
            yield "progress", str(row["well"]), step, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            metrics = (row[key] for key in ("precision", "recall", "f1", "auc", "alarm_rate", "false_alarm_rate"))
            yield ("score", w.NAMES[row["detector"]], int(row["seed"]), *(float(value) for value in metrics))


@workflow.output_stream
async def evaluate(
    table: str = "",
    fit_normal: int = 6,
    seeds: int = 5,
    original_scoring: bool = False,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, str, int, float, float, float, float, float, float]:
    """Score the four detectors and two benchmarks against the expert labels of real 3W instances.

    ``table`` is CSV text with the columns instance, well, pck, glck, tpt and class, where class 0 marks normal operation. Empty, it stands for the bundled sample of 30 instances of WELL-00001 and WELL-00006. Per well, the earliest ``fit_normal`` normal instances fit the detectors and the other instances, normal and faulty, test them. ``seeds`` sets the number of random seeds of the isolation forest. With ``original_scoring`` the detectors are fitted on all instances and scored on the same rows, as in the notebook.

    The answers are rows of nine fields, and field 0 names their kind.

    - ``("split", well, test instances, test rows, share of anomalous rows, fit instances, 0, 0, 0)``
    - ``("progress", well, step, 0, 0, 0, 0, 0, 0)``
    - ``("score", detector, seed, precision, recall, F1, ROC AUC, alarm rate, false alarm rate)``

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("fit_normal", fit_normal, 1, 1000)
    _check("seeds", seeds, 1, 20)
    rows = _evaluate(table, fit_normal, seeds, original_scoring)
    async for row in _from_thread(rows):
        yield row


def _detect(table: str, fit_rows: int, seed: int) -> Iterator[tuple]:
    text = table if table.strip() else w.instance_csv(w.EXAMPLE_INSTANCE)
    rows, limits = w.detect(text, fit_rows, seed)
    yield "limits", 0, "", 0.0, *(float(limits[name]) for name in w.DETECTORS), 0, -1
    for r in rows:
        alarms = sum(r[f"{name}_flag"] for name in w.DETECTORS)
        yield (
            r["part"], r["row"], r["timestamp"], r["pck"], r["zscore_score"], r["iforest_score"],
            r["lof_score"], r["pca_score"], alarms, r["label"],
        )


@workflow.output_stream
async def detect(
    table: str = "",
    fit_rows: int = w.EXAMPLE_FIT_ROWS,
    seed: int = 42,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, str, float, float, float, float, float, int, int]:
    """Fit the detectors on the first rows of a sensor record, taken as normal operation, and score all rows.

    ``table`` is CSV text with the columns pck, glck and tpt, one row per time step, and optionally timestamp and class. Empty, it stands for the bundled 3W instance WELL-00001_20140124083303, an abrupt increase of BSW that starts at row 4401, at 10 s steps. ``fit_rows`` is the number of leading rows that fit the detectors.

    The answers are rows of ten fields, and field 0 names their kind.

    - ``("limits", 0, "", 0, z-score limit, forest limit, LOF limit, PCA limit, 0, -1)``
    - ``(part, row, timestamp, PCK, z-score, forest score, LOF score, PCA error, number of alarms, label)``, where part is "fit" or "scored" and label is the class of the row or -1 without one

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("fit_rows", fit_rows, 200, w.MAX_ROWS)
    _check("seed", seed, 0, 2**31 - 1)
    rows = _detect(table, fit_rows, seed)
    async for row in _from_thread(rows):
        yield row


@workflow.unary
def instance(name: str = w.EXAMPLE_INSTANCE) -> str:
    """One bundled 3W instance as CSV text, with the columns timestamp, pck, glck, tpt and class, at 10 s steps.

    An unknown ``name`` raises an error that lists the bundled instances.
    """
    return w.instance_csv(name)


@workflow.input_stream
async def summarize(
    readings: WorkflowStreamInput[float, float, float],
    fit_rows: int = 1000,
    seed: int = 42,
) -> str:
    """Count the alarms of the four detectors over a streamed record of sensor readings.

    ``readings`` carries (PCK pressure in Pa, GLCK pressure in Pa, TPT temperature in degrees Celsius) at a fixed time step. The first ``fit_rows`` readings fit the detectors as normal operation. The answer is JSON text with the alarm count, the alarm rate and the first alarm row of each detector.
    """
    _check("fit_rows", fit_rows, 200, w.MAX_ROWS)
    _check("seed", seed, 0, 2**31 - 1)
    collected = []
    async for pck, glck, tpt in readings:
        collected.append((float(pck), float(glck), float(tpt)))
        if len(collected) > w.MAX_ROWS:
            raise ValueError(f"The stream holds more than {w.MAX_ROWS} readings. Resample it to longer steps.")
    result = await asyncio.to_thread(w.alarm_summary, collected, fit_rows, seed)
    return json.dumps(result)


@workflow.bi_di
async def monitor(
    readings: WorkflowStreamInput[float, float, float],
    fit_rows: int = 1000,
    seed: int = 42,
) -> WorkflowStreamOutput[int, float, float, float, float, int]:
    """Score sensor readings live as they arrive.

    ``readings`` carries (PCK pressure in Pa, GLCK pressure in Pa, TPT temperature in degrees Celsius) at a fixed time step. The first ``fit_rows`` readings fit the detectors as normal operation. Later readings yield one row each, ``(reading number, z-score, forest score, LOF score, PCA error, number of alarms)``.
    """
    _check("seed", seed, 0, 2**31 - 1)
    tracker = w.Monitor(fit_rows, seed)
    count = 0
    async for pck, glck, tpt in readings:
        count += 1
        result = await asyncio.to_thread(tracker.push, pck, glck, tpt)
        if result is not None:
            s = result["scores"]
            yield count, s["zscore"], s["iforest"], s["lof"], s["pca"], sum(result["flags"].values())
