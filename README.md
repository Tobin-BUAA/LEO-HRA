# LEO-HRA: Hidden Bridges in LEO Mega-Constellations

This repository is the anonymous artifact for **Hidden Bridges in LEO
Mega-Constellations: Identifying Cascading Service Vulnerabilities via
Temporal Hypergraphs**.

The public artifact follows the final paper and contains only the Starlink
TLE evaluation. Earlier OneWeb, Walker, ablation, reinforcement, and
train/held-out experiments are intentionally excluded.

## What is reproduced

The simulator reconstructs five Starlink topology snapshots over a 90-minute
window, constructs user-to-gateway service-dependency hyperedges, computes
Hyper Bridge Centrality (HBC), and evaluates the same infrastructure target
space under two failure models.

| Paper question | Experiment | Primary CSV |
|---|---|---|
| RQ1 | HBC versus degree, betweenness, closeness, and PageRank | `RQ1_Pearson_Correlation.csv` |
| RQ2 | Partial node-capacity degradation and cascading service loss | `Leo_Attack_Simulation_CIR.csv` |
| RQ3 | Hard node outage and gateway reachability loss | `Leo_Attack_Simulation_UIR.csv` |
| RQ4 | HBC weight sensitivity | `RQ4_HBC_Weight_Sensitivity.csv` |

HBC is computed before attack injection:

\[
HBC(v,t)=
\frac{\beta_1\widehat{HE}(v,t)
+\beta_2\widehat{HE}(v,t)HF(v,t)
+\beta_3\widehat{HLP}(v,t)}
{\log(1+d_{\mathrm{phy}}(v,t))}.
\]

The default weights are `(0.50, 0.30, 0.20)`. Candidate-path weights are
normalized per user, so multiple service alternatives do not duplicate user
demand.

## Repository layout

```text
dataset/starlink.tle                 Public orbital input
src/config.py                        Paper-aligned experiment configuration
src/leo_hra.py                       LEO-HRA topology, HBC, cascade, CIR, and UIR logic
scripts/main.py                      Full RQ1-RQ3 reproduction and CSV summaries
scripts/run_hbc_weight_sensitivity.py  RQ4 reproduction
results/                              Curated CSV-only paper results
```

## Installation

Python 3.11 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, activate the environment with
`source .venv/bin/activate`.

## Reproduction

Run the complete Starlink/TLE evaluation:

```powershell
python scripts/main.py
```

Run the HBC weight sensitivity analysis:

```powershell
python scripts/run_hbc_weight_sensitivity.py
```

The full simulation is compute-intensive because it enumerates candidate
service paths for 800 user clusters over five snapshots and evaluates five
ranking methods across all attack budgets. Every reproduction script uses
random seed `12345`; `main.py` also relaunches itself with
`PYTHONHASHSEED=0`.

## Paper-aligned parameters

- Starlink TLE input: approximately 9,300 satellites
- Snapshots: 0, 22, 45, 67, and 90 minutes
- Maximum ISL range: 5,000 km
- ISL neighbors: 4
- Minimum elevation: 25 degrees
- Active beams: 12 per satellite
- User association: top-3 visible satellites
- Ground layer: 800 user clusters, 8 cities, and 10 gateways
- Attack fraction: 0%-15% in 1% increments
- CIR capacity degradation: only 40%-90% (`0.4`-`0.9`)
- UIR hard outage: only complete target removal (`1.0`)

See [docs/PAPER_ALIGNMENT.md](docs/PAPER_ALIGNMENT.md) for the
paper-to-code and paper-to-CSV mapping.

## Included results

The committed CSV files reproduce the values reported in the final paper:

- mean normalized CIR AUC: HBC `0.406`, betweenness `0.290`
- normalized UIR AUC: HBC `0.900`, strongest baseline `0.712`
- HBC UIR at 1% and 2% outage budgets: `44.8%` and `78.3%`
- sensitivity: Spearman `0.9997-0.9999`, Kendall `0.9879-0.9928`

Raw TLE elements originate from CelesTrak. Demographic and traffic
calibration sources are described in the paper.
