"""The operations, called as PERD calls them."""

import asyncio
import json
import subprocess
import sys

import pytest
from perd_worker.compiler import compile_contract

import well_anomaly as w
import workflow
from test_well_anomaly import synthetic


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


async def items(rows):
    for row in rows:
        yield row


def readings(rows=700, jump_at=550):
    frame = synthetic(rows=rows, jump_at=jump_at)
    return [tuple(float(v) for v in row) for row in frame[list(w.SENSORS)].itertuples(index=False)]


def typed(rows, op):
    types = workflow.workflow.ops[op].output_item_types
    return all(tuple(type(v) for v in row) == types for row in rows)


def test_the_operations_compile():
    assert compile_contract("well_anomaly_detection_3w", workflow.workflow) is not None
    modes = {name: op.mode for name, op in workflow.workflow.ops.items()}
    assert modes == {
        "reproduce": "unary",
        "evaluate": "output_stream",
        "detect": "output_stream",
        "instance": "unary",
        "summarize": "input_stream",
        "monitor": "bi_di",
    }


def test_importing_the_workflow_loads_no_heavy_package():
    code = "import sys; sys.path.insert(0, '.'); import workflow; print(any(m in sys.modules for m in ('pandas', 'sklearn', 'scipy')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_reproduce_answers_the_published_metrics():
    result = json.loads(asyncio.run(workflow.reproduce()))
    assert result["detectors"]["zscore"]["f1"] == pytest.approx(0.2582, abs=1e-4)
    assert result["detectors"]["iforest"]["f1"] == pytest.approx(0.5409, abs=1e-4)


def test_evaluate_streams_splits_progress_and_scores():
    rows = collect(workflow.evaluate(seeds=2))
    assert typed(rows, "evaluate")
    kinds = [row[0] for row in rows]
    assert kinds.count("split") == 2 and kinds.count("progress") == 4
    scores = {(row[1], row[2]): row for row in rows if row[0] == "score"}
    assert set(name for name, _ in scores) == set(w.NAMES.values())
    assert ("Isolation forest", 1) in scores
    flag_all = scores[("Benchmark, flag all rows", 0)]
    assert flag_all[4] == 1.0 and flag_all[6] == 0.5
    # The detectors are weak on held-out instances, and the README says so.
    assert all(row[6] < 0.75 for row in scores.values())


def test_detect_runs_on_the_bundled_instance():
    rows = collect(workflow.detect())
    assert typed(rows, "detect")
    assert rows[0][0] == "limits"
    parts = [row[0] for row in rows[1:]]
    assert parts.count("fit") > 2500 and parts.count("scored") > 2500
    faults = [row for row in rows[1:] if row[9] != 0]
    assert faults and faults[0][1] == 4401
    assert sum(row[8] > 0 for row in faults) / len(faults) > 0.9


def test_detect_takes_an_uploaded_table():
    rows = collect(workflow.detect(table=synthetic(rows=800, jump_at=600).to_csv(index=False), fit_rows=400))
    assert rows[-1][0] == "scored" and rows[-1][8] >= 1 and rows[-1][9] == 1


def test_instance_returns_csv():
    text = workflow.instance("WELL-00006_20170206210031")
    assert text.startswith("timestamp,pck,glck,tpt,class")


def test_summarize_counts_alarms_of_a_stream():
    result = json.loads(asyncio.run(workflow.summarize(items(readings()), fit_rows=400)))
    assert result["scored_rows"] > 250
    assert result["detectors"]["zscore"]["first_alarm_row"] <= 552


def test_monitor_scores_after_the_fitting_rows():
    rows = collect(workflow.monitor(items(readings(rows=460, jump_at=430)), fit_rows=400))
    assert typed(rows, "monitor")
    assert [row[0] for row in rows] == list(range(401, 461))
    assert rows[-1][5] >= 1


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: workflow.evaluate(seeds=0), "seeds"),
        (lambda: workflow.evaluate(fit_normal=40), "fit_normal"),
        (lambda: workflow.evaluate(table="a,b\n1,2"), "no column"),
        (lambda: workflow.detect(fit_rows=10), "fit_rows"),
        (lambda: workflow.detect(table="pck,glck\n1,2"), "no column"),
        (lambda: workflow.monitor(items([]), fit_rows=5), "fit_rows"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        collect(call())


def test_bad_arguments_of_the_unary_and_input_operations_are_refused():
    with pytest.raises(ValueError, match="not a bundled instance"):
        workflow.instance("nothing")
    with pytest.raises(ValueError, match="fit_rows"):
        asyncio.run(workflow.summarize(items(readings(rows=300)), fit_rows=400))
