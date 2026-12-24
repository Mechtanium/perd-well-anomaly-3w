"""Build the bundled 3W sample from a local copy of the 3W Dataset.

The script is kept for provenance and is not run by the workflow. It reads real instances of wells WELL-00001 and WELL-00006 from the parquet files of the 3W Dataset 2.0.0 (Petrobras, CC BY 4.0), keeps three sensors and the label, drops rows without a label, averages the readings over 10 second blocks and writes one gzip-compressed CSV file.

Usage: python scripts/prepare_3w_sample.py PATH_TO_3W_REPOSITORY
"""

import sys
from pathlib import Path

import pandas as pd

SENSORS = {"P-MON-CKP": "pck", "P-JUS-CKGL": "glck", "T-TPT": "tpt"}
WELLS = ("WELL-00001", "WELL-00006")
STEP = "10s"


def main(root: Path) -> None:
    frames = []
    for path in sorted((root / "dataset").glob("*/WELL-*.parquet")):
        well = path.stem.split("_")[0]
        if well not in WELLS:
            continue
        raw = pd.read_parquet(path)
        if "timestamp" in raw.columns:
            raw = raw.set_index("timestamp")
        raw = raw[list(SENSORS) + ["class"]].rename(columns=SENSORS)
        raw = raw[raw["class"].notna()]
        # The label of a block is its most severe label, so that short events survive the averaging.
        labels = raw["class"].astype(int).resample(STEP).max()
        values = raw[list(SENSORS.values())].resample(STEP).mean()
        block = values.join(labels).dropna(subset=["class"])
        block["class"] = block["class"].astype(int)
        block.insert(0, "instance", path.stem)
        block.insert(1, "well", well)
        block.insert(2, "event_type", int(path.parent.name))
        frames.append(block.reset_index())
    table = pd.concat(frames, ignore_index=True)
    table["timestamp"] = table["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for name in ("pck", "glck"):
        table[name] = table[name].round(0)
    table["tpt"] = table["tpt"].round(4)
    out = Path(__file__).resolve().parents[1] / "data" / "3w_sample" / "wells_1_6_10s.csv.gz"
    table.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})
    print(out, len(table), table["instance"].nunique())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
