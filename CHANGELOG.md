# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Sensor record**, as JSON lists of records, in place of a CSV upload. `tools/to_json.py` makes such a file from CSV.
- `detect` and `evaluate` accept the file as the new optional parameter `data` and read it from the file manager. Earlier parameters and all answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.0

- First version as a PERD workflow, ported from the Well Data Analytics Project notebooks of Nisanur Erdal.
- The four detectors fit on normal operation and set their thresholds from the fitting rows, so they can score new data.
- A sample of 30 labelled real instances from the 3W Dataset allows an evaluation against expert labels, with whole instances held out.
- A z-score benchmark on the raw sensors and a rule that flags all rows stand beside the detectors.
- An operation repeats the published metrics of the original notebook.
