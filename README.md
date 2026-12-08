# LogPulse: Predictive Incident Intelligence

A multi-agent system that turns historical logs into predictive reliability insights.
Built for the Bosch hackathon on two **Loghub** datasets that cover different environments:

| Dataset | Environment | Role in LogPulse |
|---|---|---|
| **BGL** (4.7M lines, 215 days) | Supercomputer infrastructure | Anomaly detection, early-warning signals, **failure prediction with lead time** |
| **OpenStack** (208k lines) | Cloud platform (nova-api, nova-compute, nova-scheduler) | A second log format, **correlation across services**, latency and HTTP signals |

The datasets are **never merged**. They share one pipeline, and each keeps its own baselines and evaluation.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# Data (Loghub, via Zenodo record 8196385):
#   data/raw/BGL.log (+ BGL_2k.log, BGL_2k.log_structured.csv)
#   data/raw/openstack/openstack_{normal1,normal2,abnormal}.log, anomaly_labels.txt
#   (+ OpenStack_2k.log, OpenStack_2k.log_structured.csv)

.\.venv\Scripts\python -m logpulse.pipeline --all         # every dataset (about 100 s)
.\.venv\Scripts\python -m logpulse.pipeline --dataset openstack
.\.venv\Scripts\python -m logpulse.evaluate_parsing       # parsing accuracy against Loghub ground truth
.\.venv\Scripts\python -m logpulse.agents.log_analysis --all     # M2: detect anomalies, early warnings
.\.venv\Scripts\python -m logpulse.agents.correlation --all      # M3: alerts -> incidents
.\.venv\Scripts\python -m logpulse.agents.prediction --all       # M3: incident risk (about 1 min)
.\.venv\Scripts\python -m logpulse.agents.recommendation --all   # M3: actions, confidence, impact, recovery
.\.venv\Scripts\python -m logpulse.agents.advisor --all --eval   # M4: scripted questions, graded
.\.venv\Scripts\python -m logpulse.agents.advisor --ask "What should I do?"   # ask at the demo moment
.\.venv\Scripts\python -m logpulse.run --all --skip-pipeline   # or: every agent in order (about 2.5 min)
.\.venv\Scripts\streamlit run app/dashboard.py            # dashboard
.\.venv\Scripts\python -m pytest -q tests                 # 57 tests
```

## Milestone 1: Setup and exploration (done)

| Step | Module | What it does |
|---|---|---|
| Ingest | `ingest.py` | **One adapter per dataset**, all producing the same event table (service, level, entity, group, latency, HTTP status, request id, …). Corrupted lines are kept and flagged. |
| Privacy | `pii.py` | Masks IPs, emails, MAC addresses, account IDs, users and secrets **before** anything is stored or shown |
| Parse | `templates.py` | Drain3 on unique variable-masked messages, plus **keyword refinement**: templates are split when they differ only by meaningful words (`VM Paused` vs `VM Started`, `GET` vs `DELETE`) |
| Key events | `taxonomy.py` | Transparent categories: crash_dump, memory, network, io, timeout, restart, job_kill, software_error, api_request, vm_lifecycle, capacity, … |
| Metrics | `metrics.py` | Per service per time window (BGL 5 min, OpenStack 1 min): volume, errors, fatals, error rate, new templates, entities, **latency p50/p95, HTTP 4xx/5xx**, category counts. Gaps in log collection are excluded, not filled with zeros. |
| Insights | `profile.py` | `profile.json` and `insights_m1.json`, findings generated automatically from the data |
| Dashboard | `app/dashboard.py` | Dataset switch · Overview · Logs (raw → structured → event type, baselines) · Anomalies · Early warnings · Incidents · Risk & actions · Report |

### Results

| | BGL | OpenStack |
|---|---|---|
| Lines | 4,747,963 | 207,820 |
| Templates | 528 | 71 |
| **Parsing accuracy** (grouping accuracy on Loghub's labelled 2k samples) | **99.45%** | **100%** |
| Published Drain result, for reference | about 96% | about 73% |
| Runtime | about 90 s | about 13 s |

The parsing accuracy is measured against Loghub's labelled 2,000-line samples. The masking rules are general (UUIDs, HTTP methods, IP lists, keyword refinement) and were designed while inspecting these samples.

### Key findings
- **BGL:** 4.7M lines reduce to 528 templates. Errors come in storms (42k error lines in the worst 5-minute window). **64.8% of error-or-worse lines are not real alerts**, so alerting on severity would mostly produce false alarms. Rack R30 produces 17.7% of all errors.
- **OpenStack:** **every** fault-injected line is logged below ERROR, and none of the ERROR lines are faults, so severity filters cannot see these failures at all. However, **requests on the faulty VMs have p95 latency of 49.5 s, against 1.0 s normally**, which is a direct behavioural early-warning signal.

## Milestone 2: Detect and warn (done)
Log Analysis Agent (`logpulse/agents/log_analysis.py`): four label-free detectors (metric spike, new pattern, unusual event mix via Isolation Forest, unusual error) add up to one score; threshold = 98th percentile of the learning period. BGL held-out: F1 0.82 vs 0.69 for alerting on error lines, 98% of incidents flagged, 59% fewer false alarms. OpenStack: 4 of 4 faulty VMs found, 1 false alarm.

## Milestone 3: Correlate, predict, recommend (done)
| Agent | Output | Result on unseen data |
|---|---|---|
| Correlation (`agents/correlation.py`) | `incidents.json` | BGL 607 alerts → 464 incidents; merged alerts share the labelled cause 78% vs 64% by time alone. OpenStack: 4 of 4 faulty VMs traced across nova-api and nova-compute |
| Prediction (`agents/prediction.py`) | `risk.parquet` | BGL: LightGBM retrained weekly; High risk = 1.65× the incident rate, average precision 0.25 vs 0.19 chance (a modest gain, reported as measured). OpenStack: all 4 faulty VMs rated High |
| Recommendation (`agents/recommendation.py`, `playbooks.yaml`) | `actions.json` | Playbook fits the labelled cause: High confidence 18 of 18, Low 57%. Recovery time: usual time plus a running update |

## Milestone 4: Advisor and end-to-end demo (done)
Advisor Agent (`agents/advisor.py`) answers "why is this happening?" and "what should I do?" through 8 tools over the files above (system status, risk, metric vs its learning-period baseline, incident, recommendation, top risks, log search, most affected).

- **Replay:** every answer is "as of" a chosen moment in the unseen period; nothing after it is used (tested). The dashboard's **Advisor** page has the time controls, the chat, and a separate "what happened next" reveal for grading.
- **Offline by default:** a rules engine routes the question to the tools and writes the answer with its evidence. Scripted check: 12 of 12 standard questions reach the right tool and cite evidence, on both datasets, in under 0.25 s.
- **Honest about missing data:** neither dataset has CPU readings, and OpenStack's vCPU/memory/disk gauges never change, so the Advisor says so and points to the closest real signal (memory errors on BGL, API latency on OpenStack).
- **Optional Claude layer:** with `pip install anthropic` and credentials (`ant auth login`, or set `ANTHROPIC_API_KEY`), Claude (`claude-opus-5-5`) plans the tool calls and words the answer from the same tools. Any failure falls back to the rules engine.
- **Check new logs (New logs page, or `python -m logpulse.newlogs --dataset bgl [--file my.log]`):** checks log lines LogPulse has never seen using only what it already learned. The learning period and alert line are pinned, new messages are matched to the known types (or flagged as new), the saved prediction model is applied without retraining. Built-in samples: the last 2.5 days of BGL (never seen by the saved model) and the OpenStack fault run checked against the healthy runs only. BGL sample: 4 of 4 labelled incident periods found, 0 false alarms, about 80 s; and the scores match the full analysis exactly for the same windows, which shows nothing looks ahead.
- **Quick scan of any log (New logs page → Quick scan, or `python -m logpulse.quickscan my.log`):** detects the time format by itself, mines message types with Drain, learns normal from the first 30% of the file and flags problem-line bursts, never-seen problem messages, volume jumps and silence. Loghub samples of other systems are in `data/samples/loghub/`. No incidents, prediction or accuracy claim unless the file carries labels.
- **One command or one click:** `python -m logpulse.run --all` runs every agent in order. The Overview page's **Run LogPulse** button does the same for one dataset, shows each agent's progress live, and replaces the results only if every step succeeds (`--staged`).

Full explanation, demo script and judge Q&A: [WALKTHROUGH.md](WALKTHROUGH.md). Diagrams: `docs/flowchart.png`, `docs/flowchart_m3.png`, `docs/architecture.png`.

## Data layout (shared with Day 2)
`data/processed/<dataset>/`: `events.parquet`, `templates.parquet`, `metrics.parquet`, `profile.json`, `insights_m1.json`, `parsing_eval.json`, `line_offsets.npz`

The `label` and `is_alert` columns, and every column starting with `gt_`, are **ground truth**. They are used for evaluation only and never as features.
