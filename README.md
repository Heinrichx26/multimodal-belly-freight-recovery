# Multimodal belly-freight recovery frontier

This repository provides the replication code for the study *Emissions Cost of Restoring Displaced Belly Freight after Passenger-Flight Cancellations: A Time-Feasible Multimodal Recovery Frontier*.

The code constructs a time-feasible air--ground recovery network for belly freight displaced by passenger-flight cancellations. It estimates expected freight and mail exposure from public traffic records, builds recovery paths across later passenger services, cross-carrier timetable access, alternate airports, and road movements, and solves mixed-integer recovery frontiers under fixed service targets and delivery deadlines.

## Repository contents

- `src/trd_multimodal_recovery.py`: public-data preparation, exposure construction, residual capacity, and emission factors.
- `src/trd_time_expanded_recovery.py`: time-expanded path construction and mixed-integer recovery optimization.
- `src/trd_primary_full_year.py` and `src/trd_summarize_full_year.py`: monthly experiments and annual aggregation.
- `src/trd_input_validation.py` and `src/trd_cross_year_validation.py`: validation of exposure ordering and magnitude.
- `src/trd_greedy_policy.py` and `src/trd_operational_policy_benchmark.py`: same-boundary sequential allocation and operating-rule comparisons.
- `src/trd_capacity_sensitivity.py`, `src/trd_joint_stress_audit.py`, and `src/trd_execution_conditioned_audit.py`: capacity, demand, and observed-timing stress tests.
- `src/trd_main_method_experiments.py` and `src/trd_main_method_summary.py`: common-design method-family comparison.
- `src/trd_external_validation_summary.py`, `src/trd_emission_factor_sensitivity.py`, `src/trd_aircraft_type_capacity_audit.py`, and `src/trd_observed_network_audit.py`: external validation and robustness checks.
- `src/plot_*.py`: figure-generation scripts that read saved aggregate outputs.
- `data/`, `results/`, and `figures/`: empty working directories created for local replication outputs.

## Public data sources

Raw public records are excluded from this repository. Download the source files from the agencies listed below and place them under `data/` using the structure described by the scripts.

- Bureau of Transportation Statistics Reporting Carrier On-Time Performance: <https://transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ>
- Bureau of Transportation Statistics T-100 Domestic Segment: <https://transtats.bts.gov/Fields.asp?gnoyr_VQ=GEE>
- OurAirports airport locations: <https://ourairports.com/data/airports.csv>
- United States Environmental Protection Agency Greenhouse Gas Emission Factors Hub: <https://www.epa.gov/climateleadership/ghg-emission-factors-hub>
- Federal Aviation Administration Advisory Circular 120-27F: <https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_120-27F.pdf>
- Federal Aviation Administration all-cargo landed-weight airport statistics: <https://www.faa.gov/airports/planning_capacity/passenger_allcargo_stats/passenger>
- Bureau of Transportation Statistics Form 41 Schedule P-1.2: <https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FMI&QO_fu146_anzr=b0-gvzr>
- San Francisco International Airport cargo records: <https://data.sfgov.org/Transportation/Air-Traffic-Cargo-Statistics/u397-j8nr>
- Detroit Metropolitan Wayne County Airport cargo reports: <https://www.metroairport.com/business/about-wcaa/facts-figures/aviation-statistics>
- OpenAP aircraft-performance and emission-factor model: <https://github.com/TUDelft-CNS-ATM/openap>

The repository contains no confidential booking, loading, customer, or shipment-level records.

## Environment

Python 3.10 or later is recommended.

```powershell
python -m pip install -r requirements.txt
```

The main workflow uses NumPy, pandas, SciPy mixed-integer optimization, OpenPyXL, Pillow, Matplotlib, Requests, and BeautifulSoup.

## Reproduction workflow

Run commands from the repository root after downloading the public inputs:

```powershell
python .\src\download_public_data.py
python .\src\trd_time_expanded_recovery.py --months 1 --label smoke
python .\src\trd_primary_full_year.py --months all
python .\src\trd_summarize_full_year.py
python .\src\trd_input_validation.py
python .\src\trd_cross_year_validation.py --reference-year 2024 --current-year 2025 --months all
python .\src\trd_greedy_policy.py --months all --deadline-hours 24 --recovery-target 0.80
python .\src\trd_operational_policy_benchmark.py
python .\src\trd_capacity_sensitivity.py
python .\src\trd_joint_stress_audit.py
python .\src\trd_execution_conditioned_audit.py --months all --label full_year --time-limit-seconds 300
python .\src\trd_summarize_execution_conditioned_audit.py --input results\trd_execution_conditioned_audit\full_year_monthly.csv --label full_year
python .\src\trd_main_method_experiments.py
python .\src\trd_main_method_summary.py
python .\src\plot_recovery_frontier_figures.py
python .\src\plot_monthly_recovery_evidence.py
python .\src\plot_input_validation.py
python .\src\plot_spatial_and_robustness_evidence.py
```

The smoke run checks data paths and model construction on one monthly network before the full-year experiment. Full-year outputs are written to `results/`; plotting scripts read saved aggregate outputs and write figures to `figures/`.

## Interpretation boundary

The exposure quantity is an expected freight-and-mail amount attached to a cancelled passenger service using carrier--route--month traffic. The recovery frontier is a network-level estimate under the stated timetable, residual-capacity, handling-time, road-connectivity, and emission-factor assumptions. Shipment-level manifests, commodity compatibility, accepted bookings, and customer-specific service penalties require operational records outside the public data.
