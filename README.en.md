# FleetCare 4.0.0

[Download release](https://github.com/lzy20050802-arch/fleet-maintenance-analytics/releases/latest) · [CI results](https://github.com/lzy20050802-arch/fleet-maintenance-analytics/actions/workflows/ci.yml)

**Research release for local use.** Extract the full archive and open [index.html](index.html) offline. The Chinese-language dashboard and reports cover risk ranking, inspection capacity, five-day scheduling and batch monitoring. Start with [release checks](reports/发布验收.md) and [attribution](NOTICE.md).

The default risk policy identified 7 of 101 urgent vehicles among 50 selections on a test fleet of 5,045. A second model improved average precision but tied at 7 hits on the reused test split. A simulated workshop allocated 44 jobs over 111 working hours. A field pilot is needed to establish operational value.

## Run locally

A retrospective truck inspection study using the [Scania Component X dataset v2](https://doi.org/10.5878/jvb5-d390). The primary policy ranks vehicles by the combined probabilities of classes 3 and 4. A second policy ranks positive expected cost reductions for a simulated inspection versus observation decision. Both face a capacity of 50 vehicles.

See the [test capacity table](results/test_capacity.csv), [review list](results/inspection_list.csv) and [Chinese guide](README.md). Use a fresh Python 3.13 virtual environment in the project root. The frozen release runs without training data.

```sh
python -m pip install -r requirements.txt
python pipeline.py check
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Run `python -m uvicorn api:app --host 127.0.0.1 --port 8000` and then `python api_demo.py` in another terminal. The [API](docs/API.md) scores sensor histories, schedules work, monitors shifts and stores summaries in SQLite. Keep the service on loopback. It has no authentication or TLS.

To regenerate workshop results run `python pipeline.py replay`. To reproduce the study in a separate, clean extraction with curl available, run `python pipeline.py full`. Compare from the untouched copy with `python compare_results.py PATH_TO_RETRAINED_PROJECT`. See the [deployment guide](docs/部署与复现.md) for details.

Each training vehicle contributes up to six eligible historical cuts with equal total vehicle weight. Unknown 48-unit outcomes are excluded. Out-of-fold LightGBM margins are calibrated by multinomial regression with vehicle-disjoint folds. Each evaluation vehicle contributes one visible cutoff. Time is relative and costs are hypothetical units. Repair events do not establish breakdowns or actual savings. See [attribution and data layout](data/README.md). AI-assisted implementation.

## Stage 3 — Multi-day workshop scheduling

Stage 3 compares MILP, greedy and density scheduling under simulated workshop constraints. Run `python run_v3.py` from the repository root to build the scenario comparisons from `results/test.csv` and `results/validation.csv`. The workshop configuration is in [docs/workshop.json](docs/workshop.json).

To schedule your own work orders, use the example inputs below. Choose a new or empty output directory for each run.

```sh
python schedule.py --orders examples/work_orders.csv --config examples/workshop.json --out output/demo
```

The input CSV supplies one job type and five predicted class probabilities per vehicle. The configuration defines job durations, skill requirements, staff availability, bays, spending and parts. Work hours must fit within daily shifts, and total spending and parts use must stay within their configured limits. Costs, durations and resources are assumptions that should be checked before dispatch. The scheduler uses predicted probabilities, without access to true labels. Retrospective evaluation can use observed labels to recompute relative cost reductions and urgent hits, but these measures do not establish actual savings or breakdown prevention. Schedules require local review before use. See the [intake guide](docs/接入指南.md) for input and output details.
