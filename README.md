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