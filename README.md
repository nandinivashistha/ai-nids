# AI-NIDS: How Well Do ML Intrusion Detectors Generalize?

A machine-learning network intrusion detection pipeline built on CIC-IDS2017,
focused on one question: **a classifier scores 99.7% on the standard benchmark
split, but does it detect attacks it has never seen?**

## Key finding

A flow classifier (XGBoost) reaches 99.7% F1 on a random train/test split.
When an entire attack family is held out of training, detection collapses:

| Held-out family | Detection at default threshold |
|---|---|
| DoS/DDoS | 1.5% |
| PortScan | 12.1% |
| Brute force (FTP/SSH) | 0.2% |
| Bot | 0.0% |
| Web attacks | 84.4% |

Benchmark accuracy measures how well a model recognizes attacks it was shown,
not whether it detects malicious behavior in general.

## Dataset

CIC-IDS2017 (Canadian Institute for Cybersecurity), the "GeneratedLabelledFlows"
version with timestamps and source/destination IPs. After removing NaN/inf rows
and exact duplicates, 3.12M flows were reduced to 2.20M (about 30% removed),
with 69 flow features.

## Experiments

All experiments use XGBoost (200 trees, depth 8) as a binary detector
(benign vs. attack) on 69 flow features. IP addresses, ports, and timestamps
are excluded from the features.

### 1. Random split vs. per-day chronological split

| Split | Precision | Recall | F1 | False positive rate |
|---|---|---|---|---|
| Random 70/30 | 0.9979 | 0.9969 | 0.9974 | 0.038% |
| Per-day chronological | 0.9971 | 0.9972 | 0.9971 | 0.047% |

**Limitation:** most attack types occur in a single time window on one day, so
the chronological test set contained no samples of 8 of the 14 attack classes
and 99.8% of its attack flows came from DDoS and SSH-Patator. This comparison
does not show temporal robustness, so it is not used as evidence. The random
split also hides weak classes: even there, Bot was detected only 58.8% of the
time.

### 2. Leave-one-family-out (unseen attacks)

Each attack family was removed from training entirely and used only for
testing. Benign traffic was split chronologically within each day.

| Held-out family | Attack flows | Detection rate | False positive rate |
|---|---|---|---|
| DoS/DDoS | 321,759 | 1.5% | 0.06% |
| PortScan | 1,956 | 12.1% | 1.96% |
| Brute force | 9,150 | 0.2% | 1.87% |
| Web attacks | 2,143 | 84.4% | 2.03% |
| Bot | 1,437 | 0.0% | 2.13% |

### 3. Supervised vs. anomaly detection (ROC-AUC)

An Isolation Forest was trained on benign traffic only and compared with
XGBoost on the same held-out families.

| Held-out family | XGBoost AUC | Isolation Forest AUC |
|---|---|---|
| DoS/DDoS | 0.949 | 0.867 |
| PortScan | 0.927 | 0.635 |
| Brute force | 0.850 | 0.688 |
| Web attacks | 0.983 | 0.593 |
| Bot | 0.867 | 0.552 |

XGBoost ranked unseen attacks above benign traffic better than Isolation
Forest on every family. The Isolation Forest used default settings on raw
features, so it is a weak baseline, not a verdict on anomaly detection.

### 4. Threshold recalibration

Detection rate on unseen families when the decision threshold is set to hit a
target false positive rate on benign test traffic.

| Held-out family | 0.1% FPR | 1% FPR | 5% FPR |
|---|---|---|---|
| Web attacks | 0.4% | 79.8% | 88.8% |
| DoS/DDoS | 1.8% | 11.8% | 66.9% |
| PortScan | 3.4% | 7.2% | 46.7% |
| Brute force | 0.01% | 0.01% | 2.0% |
| Bot | 0.0% | 0.0% | 0.3% |

Thresholds were chosen on the benign test set, so these are best-case numbers.
Recalibration helps for attacks that resemble known ones, but brute-force and
bot traffic stay nearly invisible at any threshold.

## How to reproduce

Requires Python 3.10+.

```bash
git clone https://github.com/nandinivashistha/ai-nids.git
cd ai-nids
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; use .venv/bin/activate on Mac/Linux
pip install -r requirements.txt
pip install -e .
```

Download `GeneratedLabelledFlows.zip` from the
[CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) and extract
the CSVs into `data/raw/` (subfolders are fine). Then run:

```bash
python -m pytest                        # leakage tests
python scripts/prepare_data.py          # load, clean, save parquet
python scripts/train_baseline.py        # experiment 1
python scripts/train_holdout.py         # experiment 2
python scripts/train_anomaly.py         # experiment 3
python scripts/threshold_sweep.py       # experiment 4
```

Result tables are written to `results/tables/`. The raw data and the cleaned
parquet file are not committed because of their size.

## Project structure

```
ai-nids/
├── src/nids/data/       # load.py, clean.py, split.py
├── scripts/             # one script per experiment
├── tests/               # train/test leakage tests
├── configs/             # feature_columns.json
├── results/tables/      # CSV outputs of each experiment
└── requirements.txt
```
## Limitations

**Dataset issues**

- CIC-IDS2017 has documented flow-construction errors (CICFlowMeter creates
  spurious "TCP appendix" flows) and labeling errors, where labels were assigned
  by time window and attacker IP rather than per flow. Two audits describe these:
  Engelen et al. (2021) and Lanvin et al. (2022).
- Benign traffic is synthetic, generated by scripted user profiles on a small
  testbed, so false positive rates here are likely optimistic compared with a
  real network.
- Each attack runs in its own time window from one or two attacker machines, so
  models may learn tool or testbed quirks instead of attack behavior. No
  feature-ablation (shortcut) check has been run yet.
- Rare classes (Heartbleed 11 flows, SQL injection 21, Infiltration 36 after
  cleaning) are too small for reliable conclusions.

**Choices that affect the numbers**

- **Deduplication:** exact duplicate flows were removed (3.12M to 2.20M rows).
  This cut PortScan from about 159k flows to 1,956, which changes class balance.
- **Timestamps:** the CSVs have no AM/PM. Hours before 08:00 are assumed to be
  PM, based on the capture window. This heuristic has not been verified against
  the dataset documentation.
- **Per-day chronological split:** flawed as an evaluation, because most attacks
  occur on a single day (see Experiment 1). It is reported for transparency only.
- **Benign false positive rate drift:** in the leave-one-family-out runs, benign
  FPR was about 2% on the later 30% of each day, versus 0.04% on a random split.
  The cause is untested. It may be a dataset artifact (later-day benign traffic
  differs) or a model weakness.

**Scope**

- Results come from one dataset and one week of traffic. They are not evidence
  about real networks, and no second dataset (such as UNSW-NB15) has been tested.
- Isolation Forest was run with default settings on raw features, so it is a weak
  anomaly-detection baseline. An autoencoder was not tried.
- Thresholds in Experiment 4 were tuned on the benign test set, so they are
  best-case numbers.
- This is an offline analysis. There is no live packet capture or real-time
  detection component.

## Future work

- Shortcut check: remove suspicious features (for example initial window sizes)
  and see whether results change.
- Repeat the leave-one-family-out experiment on UNSW-NB15.
- Stronger anomaly detectors (autoencoder) with scaled features.
- Investigate the 2% benign FPR drift by breaking false positives down per day.
- Live pipeline with Zeek or CICFlowMeter and a scoring service.