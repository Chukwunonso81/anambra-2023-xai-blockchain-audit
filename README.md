# Explainable ML & Blockchain Audit Prototype (Anambra 2023 Synthetic Benchmark)

> **Scope & Synthetic Data Notice:** One-semester scientific paper prototype evaluating anomaly triage and cryptographic commitment logging on **synthetic data** (`v2.0-anambra5720`, $N = 5,720$ polling units across 21 LGAs) calibrated to Anambra State's 2023 INEC presidential collation aggregates. **No conclusions about the actual 2023 election can be drawn from these synthetic experiments.**

## Repository Structure
- `run_experiments.py` — End-to-end synthetic generator, feature extractor, 5-seed evaluation, LOATO test, plain SHA-256 hash-chain benchmark, and chart generator.
- `contracts/AnambraElectoralXAILedger.sol` — Permissioned Solidity (`^0.8.20`) audit commitment contract.
- `scripts/deploy_and_benchmark.js` — Hardhat deployment, single-bit tamper check, replay test, and gas/latency benchmark on a single local Hardhat node.
- `data/anambra_2023_pu_synthetic_v2.csv` — Generated synthetic dataset (`seed=42`).
- `results/` — Experimental JSON metrics and evaluation figures (`figure_4_1_detection_evaluation.png`).
- `requirements.txt` — Python package dependencies.

## Parameters & Random Seeds
- **Dataset:** `5,720` polling units across `21` LGAs (`v2.0-anambra5720`), `4.5%` noisy anomaly rate across five archetypes (`A1`–`A5`).
- **Split:** `70%` train / `30%` stratified test.
- **Seeds:** `[42, 104, 202, 305, 999]`.
- **Triage Threshold:** `R_i >= 0.65` (`QUARANTINED_FOR_AUDIT`).

## Reproduction Steps
```bash
pip install -r requirements.txt
python run_experiments.py
```
For the Solidity contract on a local single-node Hardhat environment:
```bash
npx hardhat compile
npx hardhat run scripts/deploy_and_benchmark.js
```
