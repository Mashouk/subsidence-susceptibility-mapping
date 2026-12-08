# Land Subsidence Susceptibility Mapping (San Joaquin Valley, California)

An end-to-end AI system that ranks 500 m grid cells in the Tulare–Corcoran area by how susceptible they are to
land subsidence, serves the ranking as an interactive map, collects user feedback, and is monitored with Prometheus
and Grafana. Built for **EGN 6216 AI Systems** (University of Florida, Fall 2026) by Mashoukur Rahaman.

---

## 1. Project title and overview

**The problem.** Groundwater pumping has lowered the land surface of California's San Joaquin Valley by metres,
damaging canals, roads and wells. Groundwater Sustainability Agencies (GSAs) have a limited monitoring budget and must
decide where to look first.

**Who it is for.** A groundwater manager at a GSA who wants to know which parts of the area to prioritize for
subsidence monitoring.

**What the system does.**

- Builds a 5,192-cell grid (500 m) over the Tulare–Corcoran area from public data: groundwater levels (DWR),
  land use (USDA Cropland Data Layer), soil (SSURGO) and terrain (USGS 3DEP), all from 2016–2019.
- Trains a Random Forest to predict five susceptibility classes, defined from 2020–2024 InSAR ground motion (DWR TRE
  ALTAMIRA). It is evaluated with spatially blocked cross-validation (whole 5 km blocks held out).
- Serves the result as a map app (Gradio): look up a cell by clicking, by ID or by coordinates; see the prediction, its
  confidence and the observed class; try "what if" changes to the inputs; leave feedback that a reviewer can act on.
- Exports the map as a GeoTIFF for QGIS or ArcGIS, and exposes metrics that Prometheus scrapes and Grafana displays,
  with five alert rules.

**Results in one line.** Cross-validated macro-F1 is 0.429 on the reset-aware label (target 0.50, not met). When the
top 20% of cells are checked, the model finds the most-sinking cells 36.0% of the time, against 20.0% by chance and
16.6% for a simple two-indicator rule. A late-2019 persistence proxy does about as well (36.3%).

**Appropriate use.** The output is a *relative ranking based on 2020–2024 history*. It is not a forecast and not a
statement about any particular property, and nothing acts on it automatically: a person decides where to monitor.

---

## 2. Repository contents

```
subsidence-susceptibility-mapping/
├── README.md                 this file (the front door)
├── LICENSE                   MIT licence for the code (data licences: documentation/DATA_AND_EXPERIMENTS.md)
├── .gitignore  .gitattributes
├── src/                      everything that runs; run every Python command from here
│   ├── main.py               ENTRY POINT: trains the model if needed, then starts the map app
│   ├── app.py                Gradio map interface (lookup, what-if, feedback, review tab)
│   ├── prepare.py            trains the Random Forest with 5-fold block cross-validation, writes models/
│   ├── metrics.py            Prometheus metrics (counters, histograms, gauges) on port 8000
│   ├── feedback.py           SQLite feedback store with a review status
│   ├── export_geotiff.py     writes the map as a 5-band GeoTIFF to exports/
│   ├── requirements.txt      pinned packages for the running system (Python 3.12)
│   ├── requirements-notebooks.txt, requirements-export.txt, environment.yml
│   ├── models/               trained model (generated on first run, not committed; see models/README.md)
│   ├── data/                 the grid dataset, both label versions (v1, v2 in data/v2/), checksums, small rasters
│   ├── utils/                data building, label checks, evaluation and measurement scripts
│   ├── tests/                tests of the deployed app, latency test, deliberate-failure script, saved results
│   ├── notebooks/            the Milestone 3–4 notebooks (dataset, label, experiments, figure sketch)
│   ├── evidence/             outputs of the checks in utils/ and tests/ (JSON, CSV, logs from my PC)
│   ├── results/              experiment results saved by the notebooks
│   ├── exports/              the exported GeoTIFF and its CHANGELOG
│   └── figures/              figures made by the notebooks
├── deployment/
│   ├── Dockerfile            image for the app (python:3.12-slim; trains the model at build time)
│   ├── docker-compose.yml    app + Prometheus + Grafana on one computer
│   ├── docker-compose.vm.yml hardened version for a server (secrets in .env, monitoring ports local only)
│   ├── .env.example          the two settings the hardened version needs
│   └── VM_SETUP.md           step-by-step guide for a Linux VM
├── monitoring/
│   ├── prometheus/           prometheus.yml (scrape every 5 s) and alerts.yml (five alert rules)
│   └── grafana/              provisioned data source and the "Subsidence susceptibility app" dashboard
├── documentation/            project template, final report, detailed data and app notes (see section 7)
└── videos/                   where the demo video lives (see section 4)
```

| Folder | Purpose |
|---|---|
| `src/` | Core system code with the entry point, the trained model (generated), utilities, data and tests |
| `deployment/` | Containerization: Dockerfile and Docker Compose files, plus the VM guide |
| `monitoring/` | Prometheus scrape and alert configuration, Grafana data source and dashboard |
| `documentation/` | The AI system project template completed during the semester, the final report and detailed notes |
| `videos/` | The demo screencast (hosted outside GitHub; the link is in `videos/README.md`) |

---

## 3. System entry point

The entry point is **`src/main.py`**. It trains the model the first time (about 5 seconds; deterministic, seed 42),
reuses it afterwards, and starts the app. Every path in the code is relative to `src/`.

### Run locally (Python 3.12)

You need Git and Python 3.12. Nothing else (no GPU, no accounts, no API keys).

**Windows (PowerShell)**

```powershell
git clone https://github.com/Mashouk/subsidence-susceptibility-mapping.git
cd subsidence-susceptibility-mapping\src
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:REVIEW_CODE = "choose-your-own-code"     # optional: code that opens the Review tab (default "review")
python main.py
```

**macOS or Linux**

```bash
git clone https://github.com/Mashouk/subsidence-susceptibility-mapping.git
cd subsidence-susceptibility-mapping/src
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export REVIEW_CODE=choose-your-own-code       # optional: code that opens the Review tab (default "review")
python main.py
```

When it is ready it prints `Model ready: label v2, 2193 training cells, cross-validated macro-F1 0.4292 (files in src/models/)`, then:

| What | Address |
|---|---|
| The map app | http://127.0.0.1:7860 |
| Raw Prometheus metrics | http://127.0.0.1:8000/metrics |

Stop it with Ctrl+C. Other options: `python main.py --retrain` retrains from the data first;
`SUBSIDENCE_DATA=data/subsidence_dataset_processed.csv` serves the original v1 label instead of the reset-aware v2;
`PORT` and `METRICS_PORT` change the two ports.

### Run in containers (app + Prometheus + Grafana)

You need Docker Desktop (Windows, macOS) or Docker Engine with the Compose plugin (Linux).

```bash
git clone https://github.com/Mashouk/subsidence-susceptibility-mapping.git
cd subsidence-susceptibility-mapping/deployment
docker compose up --build
```

The first build downloads the images and packages and trains the model inside the image (a few minutes). Then:

| What | Address |
|---|---|
| The map app | http://localhost:7860 |
| Raw metrics | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 (Status → Targets: `subsidence-app` must be UP; Alerts: the five rules) |
| Grafana | http://localhost:3000 (user `admin`, password `admin` unless you set `GRAFANA_PASSWORD`; Grafana asks you to change it) |

Stop with `docker compose down` (add `-v` to also delete the feedback database). For a server, use the hardened file,
which refuses to start without your own secrets:

```bash
cd subsidence-susceptibility-mapping/deployment
cp .env.example .env            # Windows: copy .env.example .env    then set REVIEW_CODE and GRAFANA_PASSWORD in .env
docker compose -f docker-compose.vm.yml up -d --build
```

### Tests (from `src/`, while the app is running)

```bash
pip install gradio_client requests
python tests/deployed_tests.py          # 24 checks: valid, edge, malformed, integration, security
python tests/latency.py                 # end-to-end timing of four interactions, 40 calls each
python tests/inject_failure.py drift    # deliberate failures: db_lock, drift or down
```

---

## 4. Video demonstration

**Watch the demo:** the link is in [`videos/README.md`](videos/README.md) (the video is hosted outside GitHub
because of the 100 MB file limit).

The video, about five minutes long, shows:

1. **Start-up from a terminal:** `docker compose up --build` in `deployment/`, the three containers starting, and the
   model being trained in the image build.
2. **Using it:** looking up cells by click, by ID and by coordinates; reading the prediction, its confidence and the
   observed class; a what-if change; submitting feedback.
3. **The backend:** container logs, the raw metrics page, and the feedback entry in the Review tab.
4. **The metrics:** Prometheus targets and alerts, and the Grafana dashboard picking up the lookups just made.
5. **Breaking it:** an invalid input, then a deliberate failure (`tests/inject_failure.py`) and the alert that fires.

---

## 5. Deployment strategy

**Method: Docker Compose**, three containers on one host.

| Service | Image | What it does | Ports |
|---|---|---|---|
| `subsidence-app` | built from `deployment/Dockerfile` | the map app and its metrics endpoint | 7860 (app), 8000 (metrics) |
| `prometheus` | `prom/prometheus` | scrapes the app every 5 s and evaluates the five alert rules | 9090 |
| `grafana` | `grafana/grafana` | dashboard provisioned from `monitoring/grafana/` | 3000 |

- **The image** (`deployment/Dockerfile`, build context `src/`): `python:3.12-slim`, pinned packages from
  `src/requirements.txt`, only the five Python files and the two label files it needs. It **trains the model at build
  time** (`RUN python prepare.py`), so the container starts fast and every container from one image serves the same model.
  `--build-arg DATA_PATH=...` selects the label version.
- **State:** the feedback database lives in the `feedback-data` volume, so it survives restarts and rebuilds.
  The hardened file also keeps 15 days of Prometheus history in a volume.
- **Two Compose files:** `docker-compose.yml` for one computer; `docker-compose.vm.yml` for a server. The server version
  publishes only the app (7860) to other computers, binds metrics, Prometheus and Grafana to 127.0.0.1 (reach them over
  an SSH tunnel), restarts containers automatically and will not start without `REVIEW_CODE` and `GRAFANA_PASSWORD`
  in `.env`. `deployment/VM_SETUP.md` covers a Linux VM step by step.
- **Where it was run:** the deployment was tested on my own PC with Docker Desktop (Windows 11). The saved outputs are in
  `src/evidence/pc_*.txt`. Measured memory: app 226 MiB, Prometheus 40 MiB, Grafana 702 MiB.

---

## 6. Monitoring and metrics

**Tools:** the app exposes metrics with `prometheus_client` (`src/metrics.py`); **Prometheus** scrapes them every 5 s
(`monitoring/prometheus/prometheus.yml`) and evaluates five alert rules (`monitoring/prometheus/alerts.yml`);
**Grafana** shows a provisioned 21-panel dashboard (`monitoring/grafana/dashboards/subsidence.json`).

**Setup:** nothing extra. `docker compose up --build` in `deployment/` starts all three and wires them together. Check
http://localhost:9090/targets (the app must be UP), then open Grafana at http://localhost:3000. The dashboard
"Subsidence susceptibility app" is the home page.

**What is measured, what it tells you, and when to act:**

| Metric | What it tells you | Act when |
|---|---|---|
| `up{job="subsidence-app"}` | whether Prometheus can reach the app | it is 0 for 1 minute (alert **SubsidenceAppDown**): check `docker compose ps` and the logs, restart the app |
| `subsidence_errors_total{handler}` | handler calls that raised an error, by feature | any increase in 10 minutes (alert **SubsidenceHandlerErrors**): find the handler on the dashboard, read the traceback; for `feedback`, check the volume is writable |
| `subsidence_request_seconds{handler}` | time spent in each handler (histogram) | the 95th percentile is above 1 s for 5 minutes (alert **SubsidenceSlowResponses**); normal is about 0.03–0.3 s |
| `subsidence_prediction_confidence` | how sure the model is about the predictions being shown | the share below 0.4 leaves its normal 38–88% range in 5 minutes with at least 40 predictions (alert **SubsidenceConfidenceShift**): a change in who uses the app or in the model/data; check `subsidence_model_info` |
| `subsidence_feedback_total{feedback_type}` | Good and Bad feedback as users submit it | more than half of at least 10 entries in 7 days are Bad (alert **SubsidenceNegativeFeedback**): read them in the Review tab and act on the repeated issue |
| `subsidence_cell_requests_total`, `subsidence_invalid_requests_total` | use of each lookup channel, and lookups that found no cell | a rising share of invalid lookups means users are confused by the input; improve the instructions |
| `subsidence_low_support_views_total`, `subsidence_unlabeled_views_total` | how often users look at cells whose label is weak or missing | a high share means users rely on the least certain parts of the map; reconsider what is shown there |
| `subsidence_model_cv_macro_f1`, `subsidence_model_info` | which model, data and label version is being served, and its score | they change unexpectedly after a rebuild; re-run the checks in `src/utils/` before trusting the map |
| `process_cpu_seconds_total`, `process_resident_memory_bytes` | CPU and memory of the app | memory keeps growing, or CPU stays high when nobody is using the app |

**Evidence that it works:** three deliberate failures were run against the Docker stack on my PC
(`src/tests/inject_failure.py`). A locked feedback database fired **SubsidenceHandlerErrors**, 60 lookups of uncertain
cells fired **SubsidenceConfidenceShift**, and stopping the app container fired **SubsidenceAppDown**
(`src/evidence/pc_inject_*.txt`). The deployed tests passed 23 of 24 checks (`src/evidence/pc_deployed_tests.txt`).
The one failure: a 10,000-character ID was rejected correctly but took 5.3 s instead of under 2 s.
After the reorganization, a fresh copy of the repository was set up by following section 3 literally (Linux,
Python 3.12, without Docker) and passed 24 of 24 checks, with the Prometheus check skipped because Prometheus was not
running (`src/evidence/fresh_clone_deployed_tests_2026-12-04.json`).

---

## 7. Project documentation

| Document | What it is |
|---|---|
| [`documentation/Milestones5_6_Final_Working_Document_Rahaman.docx`](documentation/Milestones5_6_Final_Working_Document_Rahaman.docx) | The AI system project template completed during the semester (Milestones 1–6) |
| [`documentation/Rahaman_Final_Report_IEEE.pdf`](documentation/Rahaman_Final_Report_IEEE.pdf) | The final project report (IEEE conference format) |
| [`documentation/DATA_AND_EXPERIMENTS.md`](documentation/DATA_AND_EXPERIMENTS.md) | The dataset, the InSAR label and its two versions, the model experiments, known issues, file checksums, licences |
| [`documentation/APP_GUIDE.md`](documentation/APP_GUIDE.md) | How the app, its feedback loop, the metrics and the GeoTIFF export work |
| [`deployment/VM_SETUP.md`](deployment/VM_SETUP.md) | Running the hardened stack on a Linux virtual machine |
| [`src/models/README.md`](src/models/README.md) | What the trained model files are and how they are rebuilt |
| [`src/exports/CHANGELOG.md`](src/exports/CHANGELOG.md) | Versions of the exported GeoTIFF |

---

## 8. Version control practices

- **Branching:** one branch, `main`. This was a single-person project, so there were no feature branches or pull requests;
  each milestone was committed to `main` when its checks passed.
- **Commits:** the early milestones were uploaded through the GitHub web interface, which is why several commits are named
  "Add files via upload" or "Milestone 4". From Milestone 5/6 on, I committed from my own computer with messages that say
  what changed (for example "Add DWR raster trace evidence for the label check").
- **Reviewing my own changes before pushing:** I ran the deployed tests against the local Docker stack (results saved in
  `src/evidence/` and `src/tests/`), ran `src/utils/verify_data.py` to check the data files against their SHA-256
  checksums, and checked `git status` so that no `.env` file or feedback database was staged.
- **Reproducibility of results:** commits referenced in the project documents (for example `70754d4`) can be checked out
  to reproduce the numbers reported at that milestone. In December 2026 the repository was reorganized into the
  `src/ deployment/ monitoring/ documentation/ videos/` layout with `git mv`, so each file keeps its history.
- **Help received:** the instructor's milestone feedback and the classmates' peer reviews (the peer review of
  Milestone 5/6 asked which deployment metrics show the system is trustworthy, which shaped section 6 above).

---

## 9. If not applicable

| Component | Status, and why |
|---|---|
| CI/CD pipeline | **Not used.** There is one developer and one deployment target. Tests are run by hand against the running stack before pushing (section 8). A GitHub Actions workflow that builds the image and runs `tests/` would be the next step. |
| Kubernetes or other orchestration | **Not used.** Three containers on one host are enough for the expected load (a few GSA staff). Docker Compose keeps it simple to run. |
| GPU | **Not needed.** The Random Forest trains in about 5 seconds on a laptop CPU. |
| Full raw dataset | **Not in the repository.** The DWR InSAR point file (5.3 GB) and its extract (159 MB) are too large, and the licence for redistributing derived InSAR products is unclear. The repository holds the 500 m grid dataset derived from them (both label versions, about 2 MB each), which is all the system needs. `documentation/DATA_AND_EXPERIMENTS.md` explains where the raw data comes from. |
| Trained model file | **Not committed, by design.** It is rebuilt deterministically in about 5 seconds on first run and at image build time (`src/models/README.md`), so a stale model can never be served with new data. |
| Public cloud deployment | **Not used for the evaluation.** The stack ran on my PC with Docker Desktop. `deployment/VM_SETUP.md` describes the same stack on a Linux VM. |
| User accounts and HTTPS | **Not implemented.** The app holds no personal data. The Review tab is protected by a review code, and on a server only the app port is public. Accounts and HTTPS would be needed before real GSA use. |
| Demo video in the repository | **Hosted outside GitHub** because of the 100 MB file limit. The link is in `videos/README.md`. |

---

*Data sources and licences, and the full list of known issues, are in `documentation/DATA_AND_EXPERIMENTS.md`. Code
licence: MIT (`LICENSE`).*
