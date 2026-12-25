"""The page of the well anomaly workflow, with the data and settings on the left.

The Detection tab runs ``detect`` on one 3W instance or on a record of the user's. The Evaluation tab runs ``evaluate`` and sets the detectors beside two benchmarks on held-out instances. The Reproduction tab runs ``reproduce`` and compares the metrics with the published ones.
"""

import json

import perdlit as pl

import well_anomaly as w
from user_files import read_once
from workflow import detect, evaluate, reproduce

DETECTOR_FIELDS = [4, 5, 6, 7]
DETECTOR_LEGEND = ["Z-score", "Isolation forest", "LOF", "PCA error"]


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
instances = [row["instance"] for row in w.instance_list()]
table, data, problem = "", None, None
with pl.sidebar:
    pl.header("Sensor record")
    source = pl.radio("Source", ["Bundled 3W instance", "My file"], key="source")
    if source == "My file":
        data = pl.get_data(
            "Sensor record", type="json", key="data", help="A list of records with the fields pck, glck and tpt, optionally timestamp and class, one per time step. tools/to_json.py in the workflow's repository makes one from a CSV file."
        )
        if data is not None:
            _, problem = read_once(pl.session_state, data, w.read_sensors)
        rows_available = max(len(data) if data is not None and data.is_records else 0, 201)
    else:
        chosen = pl.selectbox("Instance", instances, index=instances.index(w.EXAMPLE_INSTANCE), key="instance")
        table = w.instance_csv(chosen)
        rows_available = table.count("\n") - 1
    fit_rows = pl.number_input(
        "Fitting rows",
        200,
        500_000,
        w.EXAMPLE_FIT_ROWS,
        100,
        key="fit_rows",
        help="The leading rows taken as normal operation. They fit the scaling and the detectors.",
    )
    seed = pl.number_input("Random seed", 0, 2**31 - 1, 42, 1, key="seed")

    pl.header("Evaluation")
    fit_normal = pl.number_input(
        "Normal instances for fitting, per well", 1, 50, 6, 1, key="fit_normal", help="The earliest normal instances of a well fit the detectors. All other instances test them."
    )
    seeds = pl.number_input("Seeds of the isolation forest", 1, 20, 5, 1, key="seeds")
    original_scoring = pl.checkbox(
        "Score as in the original notebook",
        False,
        key="original_scoring",
        help="The detectors are then fitted on the scored rows themselves, as in the notebook.",
    )

# ------------------------------------------------------------------------ page
pl.title("Well anomaly detection on 3W sensors")
pl.markdown(
    "Unsupervised detection of abnormal events in offshore wells from three sensors, the pressure upstream of the production choke (PCK), the pressure downstream of the gas lift choke (GLCK) and the temperature at the subsea tree (TPT). "
    "Four detectors score 17 window features, as in the notebooks of Nisanur Erdal. "
    "**On held-out 3W instances the detectors are weak.** They raise many false alarms on normal operation, and a rule that flags all rows reaches a higher F1."
)
if problem:
    pl.markdown(f"**The file cannot be used.** {problem}")

detect_tab, evaluate_tab, reproduce_tab = pl.tabs(["Detection", "Evaluation", "Reproduction"], key="tabs")

with detect_tab:
    run = pl.button(
        "Detect anomalies",
        callable=detect,
        kwargs={**({"table": table} if data is None else {"data": data}), "fit_rows": fit_rows, "seed": seed},
        key="detect",
        disabled=bool(problem) or (source == "My file" and data is None),
    )
    run_line(run, "A bundled instance takes about 5 s.")
    if fit_rows >= rows_available:
        pl.caption(f"The record has about {rows_available} rows. Choose fewer fitting rows than that.")
    scored = [row for row in run.outputs if isinstance(row, (list, tuple)) and row[0] == "scored"]
    a, b, c = pl.columns(3)
    a.metric("Scored rows", len(scored))
    a_rows = [row for row in scored if row[8] > 0]
    b.metric("Rows with an alarm", len(a_rows))
    labelled = [row for row in scored if row[9] >= 0]
    normal = [row for row in labelled if row[9] == 0]
    c.metric("False alarm rate on labelled normal rows", f"{sum(1 for row in normal if row[8] > 0) / len(normal):.0%}" if normal else "n/a")
    pl.caption("A row counts as an alarm when at least one of the four detectors flags it. Labels come from the 3W experts, where 0 is normal operation.")
    marks = [(fit_rows, "end of fitting rows")]
    first_fault = next((row[1] for row in labelled if row[9] != 0), None)
    if first_fault is not None:
        marks.append((first_fault, "first labelled fault"))
    pl.subheader("PCK pressure")
    pl.line_chart(run, x=1, y=[3], where=[(0, "scored")], labels=["Row", "Pa"], legend=["PCK"], x_marks=marks, height=220, key="pck")
    pl.subheader("Anomaly scores")
    pl.line_chart(run, x=1, y=DETECTOR_FIELDS, where=[(0, "scored")], labels=["Row", "Score"], legend=DETECTOR_LEGEND, x_marks=marks, y_scale="log", key="scores")
    pl.subheader("Alarms and labels")
    pl.line_chart(run, x=1, y=[8, 9], where=[(0, "scored")], labels=["Row", "Count or class"], legend=["Detectors in alarm", "Expert label"], x_marks=marks, height=220, key="alarms")
    pl.feed(run, fields=[4, 5, 6, 7], labels=["Z-score limit", "Forest limit", "LOF limit", "PCA limit"], where=(0, "limits"), height=90, key="limits", empty="The thresholds appear after the fitting.")

with evaluate_tab:
    pl.markdown(
        "The detectors are scored against the expert labels of 30 real 3W instances of WELL-00001 and WELL-00006. "
        "Whole instances are held out, so no window of a test event shapes the detectors."
    )
    ev = pl.button(
        "Evaluate the detectors",
        callable=evaluate,
        kwargs={"fit_normal": fit_normal, "seeds": seeds, "original_scoring": original_scoring},
        key="evaluate",
    )
    run_line(ev, "The default evaluation takes about 20 s, and 80 s with the original scoring.")
    pl.progress(ev, total=2 * seeds, field=2, where=(0, "progress"), key="evaluate_progress")
    a, b, c, d = pl.columns(4)
    a.metric("Isolation forest F1", ev, field=5, fmt=".3f", where=[(0, "score"), (1, "Isolation forest")])
    b.metric("PCA ROC AUC", ev, field=6, fmt=".3f", where=[(0, "score"), (1, "PCA reconstruction")])
    c.metric("Benchmark F1, raw z-score", ev, field=5, fmt=".3f", where=[(0, "score"), (1, "Benchmark, raw z-score")])
    d.metric("Benchmark F1, flag all rows", ev, field=5, fmt=".3f", where=[(0, "score"), (1, "Benchmark, flag all rows")])
    pl.feed(
        ev,
        fields=[1, 2, 3, 4, 5, 6, 7, 8],
        labels=["Detector", "Seed", "Precision", "Recall", "F1", "ROC AUC", "Alarm rate", "False alarm rate"],
        where=(0, "score"),
        height=320,
        key="evaluation",
        empty="The scores appear at the end of the run.",
    )
    pl.feed(
        ev,
        fields=[1, 5, 2, 3, 4],
        labels=["Well", "Fitting instances", "Test instances", "Test rows", "Share of anomalous rows"],
        where=(0, "split"),
        height=110,
        key="splits",
        empty="The split appears when the run starts.",
    )
    pl.caption(
        "About half of the test rows are labelled anomalous, so a rule that flags all rows reaches an F1 of 0.69. A ROC AUC of 0.5 marks a score without skill. "
        "The raw z-score benchmark flags a row when one of the three raw sensors lies more than three standard deviations from its mean in the fitting instances."
    )

with reproduce_tab:
    pl.markdown(
        "The original notebook fits the detectors on one normal 3W instance and scores them against pseudo labels, the union of the alarms of the isolation forest, the local outlier factor and the PCA error. "
        "Those three detectors are part of their own labels, so their precision of 1 says nothing about real faults."
    )
    rep = pl.button("Reproduce the published metrics", callable=reproduce, kwargs={}, key="reproduce")
    run_line(rep, "The reproduction takes about 5 s.")
    if rep.state == "done" and rep.result:
        result = json.loads(rep.result) if isinstance(rep.result, str) else rep.result
        rows = []
        for name, values in result["detectors"].items():
            rows.append({
                "Detector": w.NAMES[name],
                "F1": values["f1"],
                "Published F1": values["published"]["f1"],
                "Precision": values["precision"],
                "Published precision": values["published"]["precision"],
                "Recall": values["recall"],
                "Published recall": values["published"]["recall"],
            })
        pl.table(rows)
        pl.caption(f"{result['rows']} rows, {result['pseudo_anomalies']} of them pseudo anomalies.")

pl.caption("3W Dataset by Petrobras, under the Creative Commons Attribution 4.0 International licence. Method after the Well Data Analytics Project of Nisanur Erdal, under the MIT licence.")
