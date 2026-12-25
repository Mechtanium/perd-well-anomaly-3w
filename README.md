# Well Anomaly Detection 3W

This [PERD](https://perd.app) workflow detects abnormal events in offshore oil wells from three sensors of the [3W Dataset](https://github.com/petrobras/3W) of Petrobras. It adapts the [Well Data Analytics Project](https://github.com/nisaerdl/Well_Data_Analytics_Project) of Nisanur Erdal, a set of notebooks with feature engineering and four unsupervised detectors. The original README is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), and the original notebooks and data keep their folders.

**The detectors are weak.** On held-out 3W instances they raise alarms on 15 % to 83 % of the normal rows, their ROC AUC lies between 0.47 and 0.67, and a rule that flags all rows reaches a higher F1. The workflow is a transparent baseline for study and comparison, and it is not a reliable alarm system.

## Method

The sensors are the pressure upstream of the production choke (PCK), the pressure downstream of the gas lift choke (GLCK) and the temperature at the subsea Christmas tree (TPT). The readings are filled forward and backward and clipped to the 1st and 99th percentiles of the fitting data. From them the workflow builds the 17 window features of the notebooks, with lags, rolling means, a rolling standard deviation, skewness and kurtosis of PCK, a slope, differences and two sensor differences.

The features are standardized with the mean and the standard deviation of the fitting rows. Four detectors then score each row.

| Detector | Score | Alarm |
| --- | --- | --- |
| Z-score | Largest absolute standardized feature | Above 3 |
| Isolation forest | Average path length in 100 random trees, inverted | Top 1.5 % of the fitting rows |
| Local outlier factor | Local density against 20 neighbours | Top 1.5 % of the fitting rows |
| PCA reconstruction | Mean squared error after a projection on 5 principal components | Top 1.5 % of the fitting rows |

The z-score rule reads

$$\text{flag}_i = \max_j \left| \frac{x_{ij} - \mu_j}{\sigma_j} \right| > 3$$

where:

- $x_{ij}$ is feature $j$ of row $i$
- $\mu_j$ and $\sigma_j$ are the mean and the standard deviation of feature $j$ over the fitting rows

## Operations

| Operation | Mode | Purpose | Answer |
| --- | --- | --- | --- |
| `detect` | output stream | Fits the detectors on the first rows of a record and scores all rows | Thresholds, then one row per time step with the four scores, the number of alarms and the label |
| `evaluate` | output stream | Scores the detectors and two benchmarks against expert labels on held-out instances | Splits, progress and scores per detector and seed |
| `reproduce` | unary | Repeats the metrics of the original notebook | JSON text with the reproduced and the published metrics |
| `instance` | unary | Returns one bundled 3W instance | CSV text |
| `summarize` | input stream | Counts the alarms over a streamed record of readings | JSON text |
| `monitor` | bidirectional | Scores readings live as they arrive | One row of scores per reading after the fitting rows |

The page runs `detect`, `evaluate` and `reproduce`. Its first run needs no file, because it opens on a bundled instance of an abrupt increase of the basic sediment and water (BSW) fraction in WELL-00001.

## Input data

A sensor record for `detect` is a table with one row per time step and the columns below. The bundled sample has a step of 10 s, and the window lengths of the features count rows, so a record with another step changes the time span of the windows.

| Column | Content |
| --- | --- |
| `pck` | Pressure upstream of the production choke, in Pa |
| `glck` | Pressure downstream of the gas lift choke, in Pa |
| `tpt` | Temperature at the TPT, in degrees Celsius |
| `timestamp` | Optional time of the row |
| `class` | Optional 3W label, 0 for normal operation |

The first rows, 3,000 by default, must show normal operation, because they fit the scaling and the detectors. A table for `evaluate` also needs the columns `instance` and `well`.

## A file of your own

On the page, choose **My file** and press **Sensor record**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of records with the names of the columns above, such as `[{"pck": 8210000, "glck": 12100000, "tpt": 61.4}, ...]`. `python tools/to_json.py table.csv` turns a CSV file into one. In a call from Python, pass a connected file as `data`, or CSV text as `table`.

## Results

### Reproduction of the original notebook

The notebook fits the detectors on one normal instance of WELL-00001 and scores the same rows against pseudo labels, the union of the alarms of the isolation forest, the local outlier factor and the PCA error. The workflow repeats its numbers exactly.

| Detector | Published F1 | Reproduced F1 | Precision | Recall |
| --- | --- | --- | --- | --- |
| Isolation forest | 0.5409 | 0.5409 | 1.0000 | 0.3707 |
| Local outlier factor | 0.5409 | 0.5409 | 1.0000 | 0.3707 |
| PCA reconstruction | 0.5394 | 0.5394 | 1.0000 | 0.3693 |
| Z-score | 0.2582 | 0.2582 | 0.2649 | 0.2517 |

These numbers do not measure the detection of faults. The instance is labelled normal in the 3W Dataset from start to end, so all of its alarms are false alarms. Three of the detectors also form their own labels, which fixes their precision at 1.

### Held-out evaluation against expert labels

The bundled sample holds 30 real instances of WELL-00001 and WELL-00006. Per well, the six earliest normal instances fit the detectors, and the remaining 18 instances, 8 normal and 10 with faults, test them. Whole instances stay on one side of the split. The test rows number 70,410, and 52 % of them carry a fault label or a transient label. Ranges for the isolation forest span five seeds.

| Method | Precision | Recall | F1 | ROC AUC | False alarm rate |
| --- | --- | --- | --- | --- | --- |
| Z-score | 0.72 | 0.35 | 0.47 | 0.62 | 0.15 |
| Isolation forest | 0.50 to 0.66 | 0.38 to 0.59 | 0.43 to 0.61 | 0.57 to 0.64 | 0.31 to 0.46 |
| Local outlier factor | 0.48 | 0.71 | 0.57 | 0.47 | 0.83 |
| PCA reconstruction | 0.60 | 0.38 | 0.46 | 0.67 | 0.28 |
| Benchmark, z-score on the three raw sensors | 0.15 | 0.04 | 0.06 | 0.47 | 0.24 |
| Benchmark, flag all rows | 0.52 | 1.00 | 0.69 | 0.50 | 1.00 |

The false alarm rate is the share of normal test rows with an alarm. The detectors beat the raw z-score benchmark on precision, recall and F1, but only the z-score detector also raises fewer false alarms. None of them beats the rule that flags all rows on F1, because half of the test rows are anomalous, and their ROC AUC stays close to the value of 0.5 of a score without skill. The main weakness is drift between days. Normal instances recorded weeks or months after the fitting instances already look unusual to the detectors, and in WELL-00006 at least one detector flags nearly all of their rows.

With the option **Score as in the original notebook** the detectors are fitted on all instances of a well, faulty ones included, and scored on the same rows. They then flag only 1 % to 3 % of the rows, with recalls below 0.03 and F1 values below 0.06.

## Differences from the original

- **Evaluation.** The notebooks score against pseudo labels made by the detectors themselves, on the rows that fitted them. This workflow scores against the expert labels of the 3W Dataset on held-out instances, and keeps the original procedure as the operation `reproduce` and as an option of `evaluate`.
- **Data.** The repository holds features of one normal instance and no labels. The workflow adds a sample of 30 labelled real instances of two wells from the 3W Dataset 2.0.0, averaged over 10 s steps to keep the files small. A block carries the most severe label of its seconds. The script `scripts/prepare_3w_sample.py` documents the preparation.
- **Wells.** WELL-00002 has more instances, but it lacks the PCK and GLCK pressures that the features need.
- **Thresholds.** The notebook sets the alarm thresholds from the scored rows. The workflow sets them from the fitting rows at the same rate of 1.5 %, so they can be applied to new data.
- **Framework.** The workflow needs only NumPy, pandas, SciPy and scikit-learn. The TensorFlow, Matplotlib and Seaborn of the original requirements are not used.
- **LSTM autoencoder.** The README of the original announces an LSTM autoencoder, but the repository at the pinned commit has no notebook for it, so the workflow does not include one.

## Data and licences

- The code of the original is under the MIT licence, copyright 2025 Nisanur Erdal, in [LICENSE](LICENSE). The rework keeps that licence.
- The stored feature table `data/processed/features_clean.csv` is derived from the 3W instance WELL-00001_20170201020207 of the [3W Dataset](https://github.com/petrobras/3W) by Petrobras, under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).
- The sample `data/3w_sample/wells_1_6_10s.csv.gz` is derived from 30 instances of the 3W Dataset 2.0.0, under the same licence. The readings were reduced to three sensors and averaged over 10 s steps. The dataset is described in Vargas, R. E. V. et al. (2019), A realistic and public dataset with rare undesirable real events in oil wells, Journal of Petroleum Science and Engineering, 181, 106223, [doi:10.1016/j.petrol.2019.106223](https://doi.org/10.1016/j.petrol.2019.106223).

## Limits

- The detectors learn one well at a time from a few hours of normal operation, and they do not carry over to other wells.
- The scores depend on the choice of fitting rows. Fitting rows that contain a fault hide that fault.
- The workflow does not name the type of a fault.
