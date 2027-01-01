# Robust time-feasible multimodal network recovery

## Current replication materials

Use [R1](R1/README.md) for the current model, data, documented policy adaptations, results and figures. The earlier 66.6–71.4% emissions reduction claim has been withdrawn. Its comparisons varied the timing of capacity decisions, objectives and aggregation. In 64 common batches, the initial solutions meet 35 targets under robust preparation and 26 under nominal preparation. Applying the same preference to both policies gives 35 versus 30 with earlier arrivals and 29 versus 23 with later arrivals. The corresponding changes in pooled emission intensity are +7.1% and −0.35%.

The full uncertainty products for the 27 larger networks contain 24,111 states across designs. Checking inactive states whenever the initial set yields no fresh cut gives 54 certified optima in two runs per design. In a separate draw from the 2025 operating records, robust bookings meet 502 versus 443 targets under an early arrival preference and 468 versus 410 under a late preference across 1,050 matched batches. The archive includes spending controls, extra cancellations and delivery-window comparisons.

## Historical version

The following instructions and root-level research folders document the earlier formulation. The original snapshot is available at [1a04f9f](https://github.com/Heinrichx26/multimodal-belly-freight-recovery/tree/1a04f9f6212e8ab29d994f1e64f14881accd9f6a).

This repository contains the replication materials for *Robust Time-Feasible Multimodal Network Recovery under Joint Demand and Capacity Uncertainty: Exact Decomposition and an Air-Cargo Application*.

The study addresses a two-stage network recovery problem. A coordinator protects shared capacity and activates recovery resources before a joint demand-capacity state is observed. State-adaptive recourse then allocates time-sensitive demand over deadline-feasible multimodal paths. The implementation contains the extensive formulation, an integer-master multi-cut Benders algorithm, exact path-reduction rules, robust service-envelope analysis, synthetic verification, and a data-backed air-cargo application.

## Repository structure

- `src/omega_recovery/`: model, scenario, exact decomposition, structural-audit, aviation, and plotting modules.
- `data/open_data_manifest.csv`: source manifest for the public empirical records.
- `data/emissions/`: public emission-factor tables used by the application.
- `results/omega_smoke/`: compact exactness and structural smoke checks.
- `results/omega_synthetic/`: synthetic exactness, path-reduction, and service-envelope results.
- `results/omega_air_case/`: saved annual episode summaries, audits, and counterfactual results.
- `figures/`: publication figures regenerated from saved result files.

## Environment

Python 3.10 or later is recommended. The optimization code uses the open-source HiGHS solver exposed by SciPy.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

## Smoke gates

Run the compact exactness test before larger experiments:

```powershell
python -m omega_recovery.smoke --label replication_smoke
python -m omega_recovery.air_smoke --label aviation_smoke --year 2025 --month 1
python -m omega_recovery.service_envelope_smoke
python -m omega_recovery.convex_dominance_smoke
```

Each retained result records solver identity and status. The exactness checks compare enumeration, the extensive form, and decomposition where applicable.

## Synthetic and aviation experiments

```powershell
python -m omega_recovery.synthetic_benchmark --label synthetic_replication --instances 6
python -m omega_recovery.run_path_dominance_ablation --label path_reduction_replication
python -m omega_recovery.run_service_envelope_audit --label service_envelope_replication
python -m omega_recovery.run_full_year --year 2025 --label full_year_replication
python -m omega_recovery.audit_full_year --year 2025
python -m omega_recovery.counterfactuals --mode full --label counterfactual_replication --year 2025 --month 1
```

The aviation commands require the source files listed in `data/open_data_manifest.csv`. Place each downloaded file in the manifest path under `data/`.

## Figure generation

The plotting modules read saved comma-separated value and JavaScript Object Notation result files. They run independently of the optimization experiments.

```powershell
python -m omega_recovery.plot_service_envelope
python -m omega_recovery.plot_full_year
python -m omega_recovery.plot_episode_comparison
python -m omega_recovery.plot_counterfactuals
```

## Public data sources

The empirical inputs are available from the United States Bureau of Transportation Statistics Reporting Carrier On-Time Performance and T-100 Domestic Segment databases, OurAirports, the United States Environmental Protection Agency Greenhouse Gas Emission Factors Hub, Open Aircraft Performance, Federal Aviation Administration airport statistics, Bureau of Transportation Statistics Form 41 Schedule P-1.2, San Francisco International Airport, and Detroit Metropolitan Wayne County Airport. Source addresses and local target names appear in `data/open_data_manifest.csv`.

Raw agency records remain at their source repositories. This repository provides source manifests, model code, saved aggregate results, and figure-generation scripts.

## License

The code is released under the MIT License. Each external dataset remains subject to its source agency's terms.
