# Data

`raw/ai4i2020.csv` is the **AI4I 2020 Predictive Maintenance Dataset**.

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset 601 — https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| Creator | Stephan Matzka, HTW Berlin (2020) |
| DOI | https://doi.org/10.24432/C5HS5C |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — redistribution allowed with attribution, so the file is included here unchanged |
| Size | 10,000 rows × 14 columns, 522 KB, no missing values |
| SHA-256 | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` |

`python -m src.download_data` (also the first step of `run_all.py`) checks this
checksum, and re-downloads the file from UCI if it is missing.

`processed/` is created by the pipeline (train/test split) and is not committed.

Citation: Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive
Maintenance Applications.* Third International Conference on Artificial
Intelligence for Industries (AI4I), 69–74.
