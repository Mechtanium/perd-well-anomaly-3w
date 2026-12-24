# Changelog

## 0.1.0

- First version as a PERD workflow, ported from the Well Data Analytics Project notebooks of Nisanur Erdal.
- The four detectors fit on normal operation and set their thresholds from the fitting rows, so they can score new data.
- A sample of 30 labelled real instances from the 3W Dataset allows an evaluation against expert labels, with whole instances held out.
- A z-score benchmark on the raw sensors and a rule that flags all rows stand beside the detectors.
- An operation repeats the published metrics of the original notebook.
