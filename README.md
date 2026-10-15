# Multi-Channel Privacy-Preserving Federated Unlearning (FedSecure)

A single-file NumPy reference implementation (`mc_fed_unlearning.py`) of federated learning followed by
selective unlearning on four independent "channels": agriculture, banking, healthcare and IoT. Each channel
trains its own logistic-regression model across simulated clients, then removes the influence of faulty
(label-flipped) records or whole clients without retraining from scratch, and records signed evidence of the
removal.

> **Status:** research reference code. Everything runs in one Python process; there is no networking, real
> cryptographic key exchange or deployment layer.

## What the code does

For each channel and seed (`run_channel`):

1. **Federated training.** Data is split into 5 clients (by default). Clients run local gradient steps; the
   server aggregates clipped, noised updates (`FedServer.aggregate`).
2. **Faulty clients.** The last 2 clients have 35 % of their labels flipped (`prep`). These flipped records are
   the data that later gets forgotten.
3. **Unlearning requests.** Each faulty client sends an HMAC-SHA256-signed request with a random nonce. The
   coordinator checks the signature and rejects replayed nonces (`MultiChannelCoordinator.validate`).
4. **Scheduling.** Requests are queued by priority, cost and privacy weight (`UnlearningScheduler`).
5. **Selective unlearning.** Record-level or client-level removal using an influence estimate and a Newton
   step on the aggregated gradient/Hessian statistics, followed by a few calibration rounds
   (`InfluenceEstimator`, `SelectiveUnlearner`).
6. **Baseline.** The model is also retrained from scratch on the remaining data for comparison (`acc_retrain`).
7. **Audit.** Each removal is added to a hash-chained, Ed25519-signed ledger. The script then tampers with one
   entry to confirm `verify()` detects it (`AuditLedger`).

The module docstring maps each part to numbered claims.

## Install

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # Python 3.11+
```

## Datasets

Datasets are **not included**. Place these files in `data/` (or point `--data` elsewhere):

| Channel | File | Notes |
|---|---|---|
| healthcare | `Hospital_management.csv` | Breast Cancer Wisconsin (Original) layout; `Class == 4` is the positive label |
| banking | `banking_management.csv` | UCI Bank Marketing, `;`-separated, label `y` |
| iot | `IOT-temp.csv` | Temperature log with `noted_date`, `temp`, `out/in` columns; label is `Out` |
| agriculture | `agriculture_.csv` | Needs columns `Area`, `Item`, `Element`, `Year`, `Value`; only `Element == "Yield"` rows are used, 40,000 sampled; label is yield above the item median |

Confirm each dataset's licence before redistributing it.

## Usage

```bash
python mc_fed_unlearning.py --data ./data --out ./results
python mc_fed_unlearning.py --help     # clients, rounds, clipping, noise, flip rate, etc.
```

Outputs in `--out`: `per_seed.csv`, `summary.csv` (means over seeds) and `audit_ledgers.json`.

## Metrics

Test accuracy and F1 before unlearning, after unlearning, after full retraining and for an influence-only
update; accuracy on the forgotten records; a loss-based membership-inference AUC on the forgotten records
versus test records; parameter distance to the retrained model; wall-clock time for unlearning versus
retraining; and flags for replay rejection, ledger validity and tamper detection.

