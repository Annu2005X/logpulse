# LogPulse: Day 2 plan (Milestone 3 + Milestone 4)

**Goal:** "Show the end-to-end working solution that correlates, predicts and recommends with clear evidence."

Day 1 gave us the eyes: structured events, baselines, anomaly episodes with evidence, and early-warning patterns. Day 2 adds the brain (**correlate → predict → recommend**) and the voice (**Advisor**), then joins everything into one demo.

---

## 1. Target architecture

```
Raw logs
  → Agent 1  Ingest & Parse        (done, M1)  events · templates · metrics
  → Agent 2  Log Analysis          (done, M2)  window_scores · anomalies · precursors · instances
  → Agent 3  Correlation           (M3)        incidents.json        grouped incidents + timeline + context
  → Agent 4  Prediction            (M3)        risk.parquet          risk per window/VM: High / Medium / Low + why
  → Agent 5  Recommendation        (M3)        actions.json          what to do, confidence, impact, recovery time
  → Agent 6  Advisor               (M4)        answers questions using tools over all of the above
  → Orchestrator + dashboard       (M4)        one command, one demo, "replay" mode
```

Rules carried over from Day 1:
- Each agent reads the previous agents' files and writes its own (easy to test, demo and explain).
- **Labels are used only for training targets and grading, never as live inputs.**
- Every output carries its **evidence** (numbers, log lines, IDs).
- Everything is time-split; numbers are reported on unseen time only.

---

## 2. Milestone 3: Correlate, predict, recommend

### Agent 3: Correlation and context (`logpulse/agents/correlation.py`)
Slide step 1: "Correlate related log events across services and time · Enrich with context · Build an event timeline".

**What it does**
1. **Groups episodes into incidents.** M2 found 798 episodes on BGL; many belong to the same real problem. Two episodes are linked when they are:
   - close in time (gap ≤ 30 min BGL, 2 min OpenStack), **and**
   - share scope (same rack/midplane, same VM/request, same service) **or** the same unusual error or event category.

   Linked episodes are found as connected components of a graph, and each component becomes one incident.
2. **Links services.**
   - OpenStack: follow the same **request ID / VM ID** across nova-api → nova-scheduler → nova-compute. This is real cross-service correlation.
   - BGL: follow the hardware hierarchy rack → midplane → node card → node, and components KERNEL → APP → MMCS.
3. **Mines dependency hints.** "Anomalies in component A are followed by anomalies in B within 30 min, N times" (lagged co-occurrence, learned on the training period only).
4. **Adds context to every incident.** Fields:
   - service and component;
   - environment (rack/midplane/node card, or host/run);
   - dependency path;
   - category;
   - first unusual error;
   - matching early-warning pattern.

   Version is **not present in either dataset**; we show "not available" rather than inventing it.
5. **Builds the event timeline.** One ordered list per incident, from first precursor → first anomaly → spread to other components/nodes → peak → quiet. Each entry has time, source, kind and text.
6. **Picks a root-cause candidate.** The earliest anomalous component plus its most surprising error, labelled "candidate" (not proven).

**Output:** `incidents.json`

**How we prove it works (graded with labels, unseen time)**
- Compression: 798 episodes → N incidents (fewer, bigger, clearer alerts).
- Purity: share of correlated incidents that match exactly one labelled incident (are we merging unrelated problems?).
- Coverage: share of labelled incidents covered by a correlated incident.
- OpenStack: for each faulty VM, the timeline reaches back into nova-api and the scheduler.

### Agent 4: Prediction (`logpulse/agents/prediction.py`)
Slide step 2: "Use ML/AI to predict potential incidents · identify risk patterns (error spike, resource saturation, increasing latency) · score and prioritize High / Medium / Low".

**BGL: will an incident start in the next 2 hours?**
- **Model:** LightGBM (gradient-boosted trees). It's fast, strong on tabular data, handles uneven classes, and gives **per-prediction explanations** natively (`pred_contrib`, the SHAP values), so no extra package is needed.
- **Features at time t** (all computable at time t, no future data):
  - M2 detector scores now, plus rolling max/mean over the last 30 min and 2 h;
  - trends: error count, fatal count, hardware events, new event types; slope over the last 1 h ("increasing" patterns);
  - counts of the early-warning patterns in the last 2 h;
  - time since the last incident, number of racks reporting errors, time of day.
- **Target:** an incident starts within (t, t + 2 h], trained on **quiet windows only**. Predicting an incident already in progress is easy and meaningless; this keeps the honest guard from Day 1.
- **Time split:** train on the first 50% → tune and set risk bands on the next 15% → **test on the last 35%**. M2's warning rule is re-scored on the same 35% for a fair comparison.
- **Risk bands** (set on the validation slice, not on test):
  - **High:** probability above the cut where ≥ 50% of warnings are real;
  - **Medium:** above the base rate × 2;
  - **Low:** everything else.
- **"Why" for each prediction:** the top 3 features pushing the risk up, translated to words. For example: "error spike on rack R63 (+0.21)", "link card warning seen 40 min ago (+0.12)", "fatal lines rising for 1 h (+0.08)".
- **Where:** the racks/nodes driving those features.

**OpenStack: is this VM going to fail?**
- Only 4 faulty VMs exist, too few to train a supervised model honestly.
- **Risk** = how abnormal the VM's start-up is so far vs ~1,900 healthy VMs (the M2 per-VM score, recomputed step by step as the VM runs). It's mapped to bands by the healthy-VM percentile: High > 99.9th, Medium > 99th.
- This predicts failure **before the start-up finishes** (Day 1 showed ~30 s lead).

**Output:** `risk.parquet` (time, scope, probability, band, top reasons) and `prediction_report.json`.

**How we prove it works (unseen 35%)**
- PR-AUC and ROC-AUC vs chance and vs M2's warning rule.
- At **High** risk: precision, share of incidents warned in advance, median lead time.
- Calibration (Brier score): does "70% risk" really mean about 70%?
- **Honest reporting:** if it only beats Day 1 slightly, we show that. Day 1's measured 9% vs 5% is the bar to beat.

### Agent 5: Recommendation (`logpulse/agents/recommendation.py`)
Slide step 3: "Create remediation recommendations · suggest next best actions (restart service, scale up, clear queue) · provide confidence and impact (expected recovery time)".

**What it does**
1. **Playbook** (`logpulse/playbooks.yaml`): maps each **category** to actions, ordered as *check → fix → prevent*. For example:

   | Category | Actions |
   |---|---|
   | Network / link card | Check link card status → reseat or replace link card → route jobs away from the midplane |
   | Memory error | Check ECC counts on the node → drain the node → replace the DIMM |
   | Crash dump / kernel | Collect the core file → restart the job on healthy nodes → check firmware |
   | Hardware / power / temperature | Check the power module and fans → move load off the rack |
   | OpenStack slow spawn | Check image cache and hypervisor load → retry on another host → scale compute |
   | OpenStack API errors | Check keystone token / service health → restart nova-api if failing |

2. **Fills each action with the incident's evidence**, so the recommendation says which rack, node or VM, and why.
3. **Confidence (data-driven):** how certain we are about the cause, combining category match strength, anomaly severity, prediction probability, and whether a validated warning pattern fired. Shown as High / Medium / Low with the reasons.
4. **Impact:** how many nodes/racks/VMs and services are affected, the share of the system, and whether it is spreading (from the timeline).
5. **Expected recovery time (data-driven):** the median duration of **past** incidents of the same category in the training period, with its range (25th–75th percentile). This is not a guess; it's measured.

**Output:** `actions.json`

**How we prove it works**
- Coverage: share of incidents with a matching playbook.
- **Recovery-time backtest:** predicted vs actual duration on unseen incidents (median error).
- The playbook text is expert knowledge, which we state openly; the numbers around it come from data.

### Milestone 3 checkpoint (what we show)
"One incident, end to end": correlated timeline → risk with reasons → recommended actions with confidence, impact and recovery time, all with evidence.

---

## 3. Milestone 4: Advisor and end-to-end demo

### Agent 6: Advisor (`logpulse/agents/advisor.py`)
Slide step 4: "Build an AI Advisor Agent (LLM / rules / tools) · answer 'Why is CPU high?', 'What should I do?' · explain the root cause using evidence from logs, metrics and predictions".

**Design: tools first, LLM on top**
- **Tools** are Python functions over our files. Each returns facts plus evidence:
  - `system_status(time)`: open incidents, top risks;
  - `explain_metric(metric, scope, time)`: is it above normal, since when, related anomalies;
  - `explain_incident(id)`: timeline, root-cause candidate, evidence lines;
  - `top_risks(n)`: highest predicted risk and why;
  - `recommend(id)`: actions, confidence, impact, recovery time;
  - `search_logs(text, time range)`: matching lines (PII-masked).
- **Two answer engines, same tools:**
  1. **Rules (always works, offline):** an intent router (why / what to do / status / which / when) → tool calls → templated answer. Guarantees the demo never fails.
  2. **LLM (if an API key is available):** Claude with tool use. It decides which tools to call and writes a natural answer that may only use what the tools returned, citing incident IDs and numbers. Cheap, because it runs only on questions, not on millions of lines.
- **Grounding guard-rail:** if data doesn't exist, the Advisor says so. Example: "Why is CPU high?" → "This dataset has no CPU metric. The closest signals are host memory and vCPU allocation (flat) and the latest incident… here's what is actually unusual…". Honest answers score better than invented ones.
- **Evaluation:** 12 scripted questions with expected facts; check every answer cites at least one evidence item and contains no unsupported numbers.

### End-to-end pipeline (M4)
- **One command:** `python -m logpulse.run --all` runs Agents 1 → 6 in order and writes a run log (timings, rows, outputs).
- **Replay mode** (the demo moment): pick a point in time in the unseen period, and the dashboard shows **what LogPulse knew at that moment**:
  - current anomalies;
  - the correlated incident building up;
  - risk for the next 2 h with reasons;
  - recommended actions;
  - the Advisor, ready to answer.

  Then step forward and watch the real incident arrive.

### Dashboard (kept minimal, same design system)

| Page | Question | Status |
|---|---|---|
| Overview | What does LogPulse do, and what did it achieve? | update to 6 agents |
| Logs | Raw → structured → event type | keep |
| Anomalies | What looked wrong? | keep |
| **Incidents** | What happened, across which services, in what order? | new (Agent 3) |
| **Risk & actions** | What's likely next, and what should I do? | new (Agents 4–5); Early warnings merges in here |
| **Advisor** | Ask a question | new (Agent 6), chat UI |
| Report | Day 1 + Day 2 summary and download | update |

---

## 4. Timeline for the day

| Time | Work | Done when |
|---|---|---|
| 09:00–09:30 | Install LightGBM; define the JSON formats for incidents, risk and actions; agent stubs | Formats fixed, stubs run |
| 09:30–11:00 | **Agent 3 Correlation**: grouping, cross-service links, context, timeline, root-cause candidate, metrics | `incidents.json` for both datasets + purity/coverage numbers |
| 11:00–12:45 | **Agent 4 Prediction**: features, LightGBM, risk bands, reasons, OpenStack per-VM risk, evaluation vs M2 | `risk.parquet` + honest test numbers |
| 12:45–13:15 | Lunch / buffer | |
| 13:15–14:15 | **Agent 5 Recommendation**: playbooks, confidence, impact, recovery-time backtest | `actions.json`; **M3 checkpoint ready** |
| 14:15–15:30 | **Agent 6 Advisor**: tools, rule engine, LLM layer (if key), 12-question test | Answers "Why is CPU high?" and "What should I do?" with evidence |
| 15:30–16:30 | **M4**: orchestrator, Incidents / Risk & actions / Advisor pages, replay mode | One command → full demo |
| 16:30–17:00 | Tests, README, updated architecture diagram + walkthrough, rehearsal | Demo runs twice without errors |

If time runs short, cut in this order: dependency mining → OpenStack replay → LLM layer (the rule-based Advisor still answers). **Never cut evaluation numbers.**

---

## 5. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Prediction barely beats chance on BGL | Report it honestly, show where it does work (High band, specific categories), and compare with M2 |
| No LLM API key | The rule-based Advisor uses the same tools; the LLM is an optional layer |
| Correlation merges unrelated incidents | Tighten the time gap / require shared scope; report purity |
| Recovery time is noisy | Show the range (25th–75th percentile), not one number |
| Demo slowness | Precompute everything; the dashboard only reads files (DuckDB) |

---

## 6. What the judges will see at the end

1. **Overview:** 6 agents, all done, with headline results.
2. **Incidents:** "798 episodes became N incidents", and one incident's timeline across services.
3. **Risk & actions:** "High risk for rack R63 in the next 2 h because… → do X, confidence High, impact 12 nodes, usual recovery ~40 min".
4. **Advisor:** "Why is CPU high?" → an honest, evidence-based answer. "What should I do?" → prioritised actions.
5. **Replay:** watch LogPulse warn before a real incident in unseen data.
6. **Report:** the full Day 1 + Day 2 summary, downloadable.
