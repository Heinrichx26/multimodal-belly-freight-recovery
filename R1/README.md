# Robust time-feasible multimodal recovery • R1

This directory is self-contained. Run commands from the directory containing this README. The public reference run used 64-bit Python 3.11.9, Windows, one thread per HiGHS solver and the versions in `requirements.txt`. A virtual environment is recommended.

## Check the archive

```sh
python -m pip install -r requirements.txt
python src/smoke.py
python src/report.py
python src/summary.py
python src/complete.py --summary
python src/reserve_summary.py
python src/plots.py rebuilt_figures
```

The smoke test enumerates opening choices, compares them to the integrated formulation and decomposition, exercises infeasibility and checks deletion certificates. It rewrites `results/smoke/math.json`. The reference three-demand optima are 6.35 at nominal inputs and 7.20 under the twelve states. The reporting scripts read stored decisions. Plotting uses the archived tables and reference records independently of the solver. Diagrams can be edited directly in diagrams.net. To reconstruct them with diagrams.net Desktop and Inkscape installed, run `python src/diagrams.py rebuilt_figures --drawio draw.io --inkscape inkscape` with the executable paths for your system. The paired PDF and PDF_TEX files supply the drawing and its text in LaTeX.

## Data and selection

The prepared inputs in `data/panel`, `data/validation` and `data/pilot` are sufficient for all optimizations. `data/design.md` specifies timing, exclusions and the common evaluation rule. Batch names give the month and rank. Rank 00 identifies the twelve original carrier-specific groups in `data/anchors.csv`. Ranks 01–10 identify the additional airport-pair groups. Times are minutes from the start of 2025 at the origin. Traffic and service capacities are estimated at carrier, directional route and calendar month level. The historical operating record supplies schedules, delays and disruptions. Reservation decisions and stress tests are simulations. One short ton is 2,000 pounds.

`data/open_data_manifest.csv` supplies source addresses, target names and checksums of the acquisition snapshots. Original monthly archives are available from the United States Bureau of Transportation Statistics. Retrieve the thirteen on-time files from January 2025 through January 2026, the twenty-four T-100 domestic segment files for 2024–25 and the OurAirports location table. Save each at its indicated path from this directory. The January 2026 file covers the December boundary. Source archives may be revised. The archive includes the filtered coordinates, aircraft and route aggregates, selected schedule records and the grouped San Francisco airport series. The source agencies retain their applicable data terms. OurAirports releases its data into the public domain. The repository MIT license covers the research code. The eleven-hour driving screen follows [49 CFR 395.3](https://www.law.cornell.edu/cfr/text/49/395.3).

To rebuild from the monthly archives, run the following commands before the aviation pilot. The pilot uses the complete monthly calibration panel.

```sh
python src/prepare.py data --smoke
python src/prepare.py data
python src/draw_batches.py data --pilot
python src/draw_batches.py data
```

The two CSV files in `data/emissions` supply the truck and aircraft factors. The 2025 United States Environmental Protection Agency workbook gives the vehicle-mile, short-ton-mile and aircraft rows at 422, 425 and 428 and the global warming potentials at rows 8 and 9. To independently regenerate the 70 aircraft entries, install `openap==2.6.0` and `openpyxl==3.1.5`. Obtain the 2025 workbook at the indicated hub and run `python src/factors.py data/emissions/epa_ghg_emission_factors_hub_2025.xlsx --pilot`, then repeat without `--pilot`. OpenAP uses the E75L drag polar for E170 and the B752 drag polar for B763 through its synonym table. The script checks both truck factors and the aircraft grid, and writes new values in `results/factors`. `data/previous` contains the earlier monthly and run-level performance tables solely for the reconciliation in `src/audit.py`. Its 1,882 rows include overlapping files and 14 failure rows. Each archival row is counted as recorded.

## Recompute the models

For a fresh run use a separate copy and rename its supplied `results` directory to `reference` before starting. Keep the supplied derived inputs or regenerate them as above. Higher-level cases resume from a complete JSON file with the same identifier. Use a fresh results directory for a changed specification. Each run saves its work separately. Check the printed pilot statuses and any `results/errors` entries before extending a run. Start the same command again to retry missing cases after resolving an error. Parallel workers are capped by available memory and physical cores. One run per configuration uses a 30-second allowance including generation and screening. The two timing repeats share a generated instance. Timing, equivalent optimal bases and limit statuses may vary across machines.

```sh
python src/smoke.py
python src/run.py pilot --workers 6
python src/run.py medium --workers 6
python src/run.py anchor --workers 8
python src/run.py annual --workers 8
python src/run.py scale --size 4 --workers 6
python src/run.py scale --size 12 --workers 7
python src/run.py scale --size 24 --workers 8
python src/run.py scale --size 48 --workers 6
python src/complete.py --pilot
python src/complete.py
python src/complete.py --pilot --every
python src/complete.py --every
python src/complete.py --summary
python src/interruptions.py --pilot
python src/interruptions.py
python src/bridge.py --pilot
python src/bridge.py
python src/audit.py --pilot
python src/audit.py
python src/report.py
python src/certify.py --pilot
python src/certify.py
python src/matched.py --pilot
python src/matched.py
python src/crosscheck.py --pilot
python src/crosscheck.py
python src/frontier.py --pilot
python src/frontier.py
python src/slack.py --pilot
python src/slack.py
python src/budget_check.py --pilot
python src/budget_check.py
python src/allocation.py --pilot
python src/allocation.py
python src/loading.py --pilot
python src/loading.py
python src/reserve.py --pilot
python src/reserve.py --workers 8
python src/protection.py --pilot
python src/protection.py
python src/extension.py --pilot
python src/extension.py
python src/reserve_summary.py --pilot
python src/reserve_summary.py
python src/summary.py
python src/plots.py rebuilt_figures
```

## Reading the records

### Full state products and flight losses

- The complete-product experiment starts from the first screened Benders booking for each sampled design. Independent maximum-flow and minimum-cost solves check that booking over the product. The extensive model and Benders method with delayed checks run in opposite orders on the two repeats. An additional pair of runs scans all states on every iteration. All use the same certified paths. In `results/tables/complete.csv`, EF identifies the extensive model, All identifies the full scan and BD identifies delayed checks. A pilot flag distinguishes the six eight-demand designs. The JSON records in the complete and every folders contain histories and independent revaluations. Among 27 main designs, 16 sampled bookings fail at least one service constraint, one more has higher cost under the full product and ten attain the full optimum.
- The files in `data/validation` hold an additional draw of 1,188 batches from 2025. Permute eligible groups in each month with seed 2165 plus the month number. Require at least two cancellations, complete prior rates and positive aggregate prior volume. Skip the three days on either side of any selected date at that origin, including the date itself. The exclusions include all 132 earlier batches across calendar months. Stop at 100 or exhaustion. The pilot reuses the first four drawn groups. The schedule extends into January at the year boundary. Rates always match the calendar month in the two fixed traffic years.
- `results/reserve` contains one record per drawn group and per modelled ranked group. For positive evaluation volume, test the original 24-hour service ceiling before booking. A 48-hour calculation covers the 79 cases with insufficient capacity or no timely path. For the other 1,114 cases, hold each robust booking as a lower bound and minimize preparation expenditure for a further loss of any one flight in any planning state. The same arrival preference selects an optimum. Independently enumerate each deletion at the resulting booking. The 53 infeasible batches generate 106 infeasibilities across the two preferences. An interrupted evaluation of v10-050 left a record in this folder. A quantity was 1.71e-9 below zero after conversion to short tons. Constraining numerical drift to the original booking and activation limits and rechecking cost and service completed the batch.
- In `results/tables/reserve.csv`, nominal and robust refer to the original two objectives. The funded rule spends up to the robust preparation cost on the nominal movements. The backup rule protects against another cancellation. The top rule spends up to the backup cost on the original robust movements. Both spending controls add space in arrival preference order until reaching capacity or the cap. The extended rule uses a 48-hour window and keeps existing truck commitments. The longer rule covers the separate groups below the original 24-hour target. The table distinguishes the minimum planning share, protection after a further loss and delivery under observed operation.
- `results/tables/comparisons.csv` pairs the same batches by policy and arrival preference. The reference column identifies the comparator for percentage-point changes. Resample the twelve complete months in pairs 10,000 times with seed 2165 and recalculate the difference in the fraction of targets met. The lower and upper percentiles describe variation across months of this calendar. The minimum and maximum omit one month at a time. The six analysis groups overlap. The 997 feasible drawn groups comprise 966 with the existing truck fleet and 31 needing additional trucks. The 84 longer-window cases comprise the latter 31 and 53 with a binding deadline.

### Network and aviation records

- `dispatch_order.csv` checks both release orders in all 1,477 planning states of the 76 feasible robust bookings. Compare the maximum transport cost in each batch only when all its states meet the target. Otherwise use the largest deficit in the batch. The selected flag identifies the first state of highest minimum dispatch cost. The two orders use the same bookings and resolve price ties by the original path order.
- `load_states.csv` covers 9,484 positive load and state combinations. Each row reports estimated tons, timely reservations in the booked schedule, the initial share, the separately optimized lower and upper shares, and a share from a maximin dispatch. The cost tolerance is 1e-8. The 1e-7 reporting tolerance applies to shares and service deficits. The extrema for distinct loads need not be jointly attainable. In `load_evaluation.csv` each positive load appears once at the evaluation rates. The met flag refers to its batch.
- `loading.csv` evaluates the same bookings and operating records at nine passenger weight and available space combinations. Only evaluation capacities change. For each of the 684 cases the two solves give maximum volume and least cost at the attainable target. The central combination must reproduce the archived results. The four pilot batches for the allocation and loading checks are included once in each full file.
- `policy_differences.csv` reports absolute gaps between two pairs of policies for each common batch under each pricing objective. Array columns give the largest absolute component difference. Activation and reservation refer to the advance decision, used and volume to flows by movement and by demand, and the other fields to totals. Compare components at 1e-7.

- `results/scale` uses three network families, four sizes, three seeded designs and two repeats. Seeds are 2165 plus 1,000 times the family index plus ten times the number of demands plus the design index, with indices starting at zero. EF denotes the extensive formulation and BD denotes Benders decomposition. The four suffixes denote all paths, pairwise deletion, both certificate checks and both checks with two initial inequalities. `results/tables/computing.csv` includes the six eight-demand pilot instances separately. The 504 main solves produced 500 optima and four limits without incumbents. `results/timer_before` and `results/smoke/timer.json` preserve superseded readings and the three-second timer check. The corrected run replaced all 126 solves at 48 demands. `timing_rerun.csv` matches their identifiers when the old records are present.
- `results/anchor`, `results/outage` and `results/bridge` support the twelve reference batches, cancellation and capacity tests, and the separate 60 reconciliation solves. The long files `variants.csv`, `flows.csv`, `slack.csv` and `reconciliation.csv` are in `results/tables`. In `slack.csv`, integrated is a feasible extensive-form allocation, dispatch is the state minimum at the same booking, and excess is the difference in state costs. For two state and supply combinations in April, separate dispatch reduces cost from 0.840 to 0.800 at the same booking. A first validation stopped because it required every integrated state allocation to have minimum cost. The revised test checks the minimum in each state and the common worst-cost bound separately. Prices refer to the state minimum. A zero marginal saving at a tight bound can arise with equally priced alternatives.
- `results/annual` includes 120 additional batches. Of these, 20 have missing rates, 26 have zero estimated cargo, 74 enter optimization and 64 support the common comparison. `src/policies.py` implements seven decision adaptations. In order, Zheng uses modular reservations, Lee uniform state weights, Zhang an estimated booking margin, Filom and Razavi empirical weights, Zhou supply contingencies, Ding occupancy adjustments and Zhu whole-service purchase. The shared schedule and fleet are fixed. Each policy commits capacity before evaluation. `results/tables/policies.csv` records initial policies. `additional.csv` records the two extra time objectives, alternative module sizes and early and late tied plans. `all_rules.csv` recomputes comparisons on the same 64 groups.
- `state_certificates.csv` checks all 1,639 planning states against the cumulative deadline bounds. Empty threshold fields represent unbounded requirements. `status.csv` counts cases by stage. Eligibility counts refer to batches. Repeat solves, pilot solves, original timings and replacement timings have separate rows. Detailed JSON retains master histories, preparation quantities and return statuses. `results/audit` documents matched observations, airport totals, aircraft differences and earlier results.
- In the additional charge sensitivity, the access index includes opening and reserved space. The physical objective includes committed vehicle emissions. For 74 batches we solve each objective alone, then the weighted problem with charge multiplier five. The minimum feasible access charge plus a tolerance of 1e-8 caps a fourth emissions solve in 64 batches. The 286 solves give 256 optima and 30 infeasibilities. The two pilot cases are reused. The price1 rows in `frontier.csv` are the original solutions, excluded from the new solve count. The price0 solution may reserve unused free space, so only its physical value is informative. Separate worst-state emissions across the 64 groups sum to 5,660.26 kilograms for the unit multiplier and both emission minima. The sums refer to planning stress states.
- On the common 64 batches, the initial robust and nominal solutions meet 35 and 26 targets, delivering 15.548 and 8.414 short tons. Their pooled intensities are 266.24 and 254.16 kilograms of carbon dioxide equivalent per delivered short ton. `monthly_change.csv` preserves increases, decreases and unchanged deficits. Monthly intensity averages monthly ratios with positive delivery. Pooled intensity divides all physical emissions by all delivered tons, including vehicle commitments for zero-delivery groups.
- In `matched.csv` the same preference applies to both methods. Add or subtract 0.00001 per day of scheduled elapsed time from the activation cost. Each of 256 solutions attained its original optimum within 1e-7. The 128 robust results are reused from the deadline checks. The 128 nominal results are additional optimizations. Earlier arrivals give 35 versus 30 targets and a pooled intensity change of +7.1%. Later arrivals give 29 versus 23 and −0.35%. The corresponding reductions in shortfall are 8.53% and 3.37%.
- `budget_check.csv` verifies the robust deadline test under separate integer budgets. For each prefix, a demand group contributes the absolute value of its net exposure. A supply group contributes only the reserved volume lost after its capacity shock. Add the largest exposures allowed by each budget to the nominal required volume less reserved space. Positive values give a shortfall. The script compares this calculation to enumeration on 86 full preparations, 79 feasible nominal bookings and 76 feasible robust bookings. Budgets from zero to three on each side give 3,856 plan and budget combinations and 33,632 prefix comparisons. These checks reuse the stored plans. Only the unit budgets define the reference comparison.

