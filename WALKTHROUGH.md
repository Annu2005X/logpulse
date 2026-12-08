# LogPulse walkthrough (Milestones 1, 2 and 3)

A page-by-page guide to the dashboard: what each page shows, what to say, how it works underneath, and why each tool was chosen.

Run the dashboard with `streamlit run app/dashboard.py` and open http://localhost:8501.

![How LogPulse works, Day 1](docs/flowchart.png)

![How LogPulse works, Milestone 3](docs/flowchart_m3.png)

Detailed architecture (every component, file and technology):

![LogPulse architecture](docs/architecture.png)

---

## The story in 30 seconds

> Big systems write millions of log lines. When something breaks, engineers dig through them by hand, and alerts that fire on every error line are mostly noise. LogPulse reads raw logs, learns what normal looks like, flags what isn't, explains why, and tries to spot trouble before it becomes an incident. Day 1 built the "eyes": reading and understanding logs (M1) and detecting anomalies (M2). Milestone 3 adds the reasoning: related alerts become one incident with a root cause, each quiet moment gets a risk level, and every incident gets next steps with confidence, impact and recovery time. Milestone 4 adds the Advisor: replay any moment and ask "why is this happening?" or "what should I do?", with every answer backed by evidence.

We tested it on two very different public datasets from Loghub:

- **BGL:** a supercomputer, 4.7 million lines over 215 days. Failures here are loud: errors and crashes.
- **OpenStack:** a cloud platform, about 208k lines. Failures here are silent: no errors at all, the faulty VMs are just slow.

Using both shows LogPulse isn't tuned to one system. The two are never mixed; each gets its own baseline.

---

## Part 1: The website, page by page

Use the **switch at the top right** to flip between BGL and OpenStack on any page.

### 1. Overview: "What is this and did it work?"

- **3 big numbers (BGL):** 4.7 million lines read, 98% of incidents flagged, and 59% fewer false alarms than alerting on every error line.
- **Run LogPulse button:** runs all six agents on the raw logs of the chosen dataset (OpenStack about 40 s, BGL about 4 min). The cards turn blue while an agent works and green with its time when it is done; every page then refreshes itself. Results are written to a staging folder first, so if anything fails the old results stay on screen.
- **How the agents work together:** six cards (what each agent read and wrote, with timings from the last full run), then one real incident traced through all six agents.
- **6 steps:** steps 1–4 done on Day 1 (Read and structure → Learn normal → Detect anomalies → Warn early); steps 5 (Correlate, predict, recommend) and 6 (Advise) done on Day 2.
- **What we learned (3 cards), BGL:**
  - 65% of error lines are not real incidents, so error level alone misleads.
  - Failures arrive in storms, not as a steady trickle.
  - Some failures give notice: the "link card not fully functional" message precedes incidents.
- **Say:** "Day 1 is complete. Every number here is measured on data the system never saw while it was learning."

### 2. Logs (Milestone 1): "How do messy text lines become data?"

- **One line, three stages:**
  1. A raw line, as unreadable text.
  2. Structured fields: time, service, level, node, message.
  3. An event type such as `generating core.<NUM>`, where the highlighted parts change from line to line.
- **Say:** "4.7 million lines turn out to be only 528 kinds of message. That makes logs measurable. 99% parsing accuracy against Loghub's hand-labelled answers."
- **What the logs contain:** which kinds of events dominate, and the volume of each severity over time.
- **What normal looks like:** a baseline metric with its typical value marked as a dashed line. "Anomaly detection compares every 5-minute window against these baselines." OpenStack also shows response time and host memory, disk and vCPU usage.
- **Privacy:** IP addresses and user IDs are masked before anything is stored.

### 3. Anomalies (Milestone 2): "What looked wrong, and why?"

- **BGL:**
  - The timeline shows the anomaly score over time against the dashed alert threshold. The grey area is the learning period; everything to its right is unseen data.
  - **Top anomalies** shows one row per distinct cause, each with a plain-English explanation, for example: "Unusual error … never seen in the baseline; fatal lines reached 195 against a typical 0, rack R36."
  - **Look closer:** pick one to see the evidence: which signals fired, the score around that moment, and the actual log lines.
- **OpenStack:**
  - "4 of 4 faulty VMs found among 198, 1 false alarm."
  - The chart compares every start-up step with healthy VMs; the red bar is the step that stalled.
- **Say:** "Every alert comes with its evidence. Nothing is a black box."

### 4. Early warnings: "Can we see it coming?"

- **BGL:**
  - Patterns that appear before incidents, re-tested on unseen data. Blue means it held up, grey means it didn't.
  - A comparison with simple alerting: 72% of LogPulse alerts are real vs 52% for "alert on any error line".
- **OpenStack:** a warning fires about 30 seconds before a faulty VM finishes starting.
- **Be honest:** "Advance warning on BGL is modest: 9% of incidents warned vs 5% by chance. Day 2's prediction agent is built to improve this."

### 5. Incidents (Milestone 3): "Which alerts belong together, and what happened?"

- **BGL:** 607 alerts on the unseen part become 464 incidents (1.31× fewer things to look at).
  - Two alerts are joined only if they are at most 60 min apart **and** share a place (rack, node) or a cause (the same unusual error). Time alone is not enough.
  - Proof it groups the right things: merged alerts share the same labelled cause 78% of the time, vs 64% when merging by time alone.
  - The 60-minute gap was chosen on the learning period only.
- **OpenStack:** each flagged VM is followed through its request IDs from nova-api to nova-compute; all 4 faulty VMs are traced end to end.
- **One incident, end to end:** pick an incident to see its plain summary, root cause and context (service, rack / node or VM, the path it spread along, software version: not recorded in these logs), a timeline (early warning → first error → spread → peak → recovered), and what to do.
- **Say:** "An engineer gets one story per problem, not twenty alerts."

### 6. Risk & actions (Milestone 3): "Is trouble coming, and what should I do?"

- **BGL risk:** every quiet 5-minute window gets High / Medium / Low risk of an incident in the next 2 hours, with its reasons.
  - High-risk windows are followed by an incident 32% of the time vs 19% on average (1.65×). Ranking quality (average precision) 0.25 vs 0.21 for the Day 1 score and 0.19 by chance.
  - **Be honest:** the gain is modest. Medium risk is no better than average, and only 13% of incidents got a warning vs 11% if the same alerts were slid to random times. Most BGL failures give little notice in the logs, and we show that as measured.
  - The week picker shows the risk line over time with labelled incidents shaded (for grading).
- **What pushes risk up:** the strongest signals, such as hours since the last alert, the unusual-error signal and network errors in the last 2 hours.
- **Recommended actions:** every incident gets check → fix → prevent steps naming its real rack, node or VM.
  - **Confidence** = how often that playbook matched the real cause on past incidents. High-confidence actions fit the real cause in 18 of 18 unseen cases, Low in 57%; overall 60%.
  - **Recovery time:** "usually about 5 min; 1 in 4 last over 20 min". Nothing known at the start predicted the length, so the estimate updates while the incident lasts: for incidents still going after 15 min it is off by 39 min on average instead of 71.
- **OpenStack:** 4 of the 5 High-risk VMs are the faulty ones, rated about 30 s before start-up ends; the next step is "retry the boot on another compute host".

### 7. Advisor (Milestone 4): "Ask it, as if it were live"

- **Replay time:** opens at a demo moment in the unseen period (BGL 8 Nov 2005 17:27, two minutes into a job-kill incident that the Prediction Agent had rated High risk beforehand; chosen automatically, without looking at labels). Buttons step −30 min, +5 min, +30 min, +2 h; "Choose another moment" picks any time.
- **What LogPulse knew at that moment:** anomaly score vs the alert line, the incident in progress (or none), the risk ahead, the incident's steps so far, the likely root cause and the next best action. Nothing after the replay time is used.
- **Ask LogPulse:** suggested questions or your own. Each answer shows the time it was asked for, the engine, the tools called, and an **Evidence** list of the facts behind it.
  - "Why is CPU high?" gets an honest answer: these logs have no CPU readings; here is the closest real signal and what is actually unusual right now.
  - "How long until it recovers?" gives the running estimate ("usually about 5 min; 1 in 4 last over 20 min"), and after +30 min it reports the incident as recovered.
- **What happened next (grading only):** a closed section with how the incident really ended and whether the playbook matched the labelled cause.
- **Engines:** the rules engine works offline. If the `anthropic` package and credentials are present, Claude plans the tool calls and words the answer from the same tools; any error falls back to rules.

### 8. New logs: "Does it work on logs it has never seen?"

- LogPulse learns from history once, then checks new lines **without learning again**. Three cards say what stays fixed: what normal looks like and the alert line, the known message types, and the prediction model and playbooks.
- **Built-in sample** or **Upload a file** (same format as the original logs), then **Check these logs**. Six steps turn green: read and match message types (agent 1), detect (agent 2), group into incidents (agent 3), predict risk (agent 4), recommend (agent 5). The Advisor (agent 6) is the chat afterwards.
- **Results:** incidents found, anomaly periods, risk, the anomaly score over the new logs with the alert line, and each incident with its root cause, timeline and actions.
- **BGL sample** (2–4 Jan 2006, the last 2.5 days, never seen by the saved prediction model): 4 of 4 labelled incident periods found, 0 false alarms, about 80 s.
- **OpenStack sample** (the fault run, checked against the two healthy runs only): 4 of 4 faulty VMs, 1 false alarm, about 20 s.
- **"How good was this check?"** shows the grade (only when the file has labels) and a consistency check: for the same time windows the scores are identical to the full analysis. The detectors only look backwards, so a later check gives the answer LogPulse would have given live.
- A file in the wrong format is refused with a clear message, and the previous results stay.
- Logs LogPulse already learned from (Loghub's `BGL_2k.log`, `OpenStack_2k.log`) are refused too: they are not new.
- **Quick scan · any log** (switch at the top): for logs from any other system. It finds the time format by itself (ISO, syslog, Apache, HDFS, Unix time), mines the message types, learns normal from the first 30% of the file and flags bursts of problem lines, never-seen problem messages and volume jumps. Try the Loghub files in `data/samples/loghub/`: Linux shows bursts of `Authentication failed … Permission denied` (looks like a login attack), Thunderbird a disk failure (`ide0: Wait for ready failed`). Honest limit: no incidents, prediction or graded accuracy there, because that needs the system's history and labels.

### 9. Report: "Everything in one page"

- Day 1 findings, the most affected components, Milestone 3 findings from the three new agents, the Advisor's scripted check, the hand-off files (Day 1 → Milestone 3 → Advisor), and a **Download** button for the full Markdown report.

---

## Part 2: How it works under the hood

### Milestone 1: the Ingest and Parse pipeline (`logpulse/pipeline.py`)

| Step | What happens | File |
|---|---|---|
| 1. Ingest | Each dataset has its own small adapter, and all of them output **one common format** (time, service, level, node, message…). | `ingest.py` |
| 2. Mask private data | IPs, user IDs and tokens are replaced before storage (privacy by design). | `pii.py` |
| 3. Find event types | Numbers, IDs and hex values are masked, then **Drain3** groups similar lines into templates. | `templates.py` |
| 4. Tag key events | Each template is labelled once: crash, memory error, timeout, network error, restart… | `taxonomy.py` |
| 5. Baseline metrics | For every service and every 5-minute window (1 minute for OpenStack): volume, error rate, latency, resource usage, event counts. | `metrics.py` |
| 6. Profile and insights | Automatic findings ("errors are bursty", "severity over-alerts"…). | `profile.py` |

**Why this matters:** with templates, "4.7 million random strings" becomes "528 countable event types", and countable things can be given a baseline and checked for anomalies.

### Milestone 2: the Log Analysis Agent (`logpulse/agents/log_analysis.py`)

Four independent detectors score every time window. None of them ever sees the incident labels.

| Detector | Question it asks | Method |
|---|---|---|
| **Metric spike** | Did errors, volume or latency jump far above normal? | Robust z-score against a rolling median (median and IQR resist outliers) |
| **New pattern** | Did a message appear that we've rarely or never seen? | Rarity of the template in its history |
| **Unusual event mix** | Is the combination of events odd, even if no single count is? | **Isolation Forest** (unsupervised ML) |
| **Unusual error** | Is this an error that is rare in normal times? | Errors that happen all the time score about 0, rare ones score high |

- **Combining:** the four scores add up to one anomaly score. The threshold is set on the learning period only (the first 30% of BGL's timeline).
- **Episodes:** consecutive flagged windows merge into one "period", rated high, medium or low with a one-sentence explanation built from the evidence.
- **OpenStack extra** (`instances.py`): each VM's start-up is compared step by step with about 1,900 healthy VMs, because 4 slow VMs among hundreds don't move the system totals.
- **Early warnings** (`early_warning.py`):
  - Patterns are learned on the first 30% of the timeline and re-tested on the last 70%.
  - A warning only counts if it fired during a quiet period, and it's compared with random quiet moments so it can't look better than it is.

**Why four detectors instead of one model?**

- Failures look different each time: sometimes a spike, sometimes a never-seen message, sometimes a strange mix.
- One method misses the other cases; four voting together catch more.
- Each one is explainable on its own.

### Files the agent produces (the hand-off to Day 2)

| File | Used by | What for |
|---|---|---|
| `anomalies.json` | Correlation agent | Each anomaly period with time, scope and evidence |
| `window_scores.parquet` | Prediction agent | Every window's detector scores, as features |
| `m2_report.json` | Prediction agent | Warning patterns with measured lift and lead time |
| `metrics.parquet` | Prediction agent | Per-service baselines |
| `day1_summary.md` / `.json` | People and dashboard | The Day 1 report |

### Milestone 3: three new agents (`logpulse/agents/`)

| Agent | What it does | How it is kept honest |
|---|---|---|
| **3 · Correlation** (`correlation.py`) | Links alerts that are ≤ 12 windows apart (60 min BGL, 12 min OpenStack) **and** share a place or a cause. Builds each incident's timeline, root cause (earliest anomaly with a rare error), context and the path it spread along. OpenStack: follows each flagged VM through its request IDs. | The gap was chosen on the learning period only. Graded by "do merged alerts share the same labelled cause?" vs merging by time alone. |
| **4 · Prediction** (`prediction.py`) | 23 features from the past 2 hours only (scores, error and fatal trends, racks with errors, warning patterns, category counts). LightGBM, **retrained every week** on earlier weeks. High = riskier than 99% of the previous week, Medium = riskier than 95%. Reasons = per-feature contributions (SHAP values from LightGBM's `pred_contrib`). OpenStack: too few faulty VMs to train, so risk = percentile vs healthy VMs. | Each week is scored by a model that never saw it. Tree count chosen on the validation slice. Incident-level chance baseline slides the same alerts to random times, so clustered alerts can't look better than they are. |
| **5 · Recommendation** (`recommendation.py` + `playbooks.yaml`) | Picks a playbook by incident category (check → fix → prevent) and fills in the real rack, node, VM, service and message. Adds confidence, impact (nodes, racks, share of the system, spread) and recovery time. | Playbook text is operator knowledge, stated as such. Confidence comes from each playbook's hit rate on **past** labelled incidents. Grading key: each alert type gets the category of its own alert messages, learned automatically on the learning period, no hand mapping. Recovery estimates come from past incidents only. |

**Why weekly retraining?** A single model trained on the first half of BGL stopped after 8 trees and was no better than chance: the log mix drifts over months. Retraining every week on everything seen so far fixed that and is how it would run in production.

**Why no recovery-time model?** On the learning period, nothing known when an incident starts (category, racks hit, error volume, severity) predicted its length better than one number. So LogPulse quotes the usual time and updates it as the incident goes on: an honest answer rather than a confident guess.

### Milestone 4: the Advisor Agent (`advisor.py`) and the orchestrator (`run.py`)

- **8 tools**, each a plain Python function over the files below: `system_status`, `current_risk`, `explain_metric`, `explain_incident`, `recommend`, `top_risks`, `search_logs` (DuckDB on the masked log lines), `most_affected`. Every tool takes a time and sees only data up to it.
- **Rules engine (default):** keyword intent → tool(s) → an answer built from their output, with evidence. **Claude engine (optional):** the same tools offered to `claude-opus-5-5` through the Messages API tool loop (at most 6 rounds); refusals and errors fall back to rules.
- **Graded:** 12 standard questions at the demo moment. 12/12 go to the expected tool and cite evidence on both datasets; CPU is answered honestly; slowest answer 0.2 s. Tests also check that the Advisor never shows an incident before it starts, never reveals its end while it is in progress, and never returns log lines after the replay time.
- **`python -m logpulse.run --all`** runs pipeline → log_analysis → correlation → prediction → recommendation → advisor as separate processes, stops on the first failure and writes timings to `data/processed/run_log.json` (about 2.5 min without the Day 1 pipeline).

### Files Milestone 3 produces (the hand-off to the Advisor)

| File | What for |
|---|---|
| `incidents.json` | Incident timelines, root cause, services, environment |
| `risk.parquet` | Risk level and reasons per window (BGL) or per VM (OpenStack) |
| `actions.json` | Next best action, steps, confidence, impact, recovery time per incident |
| `correlation_report.json`, `prediction_report.json`, `recommendation_report.json` | How each agent was measured |

---

## Part 3: Tech stack and why each choice

| Tool | Used for | Why it's the right choice here |
|---|---|---|
| **Python** | Everything | Standard for data and ML, fast to build in a 2-day hackathon |
| **Drain3** | Turning log lines into templates | The industry-standard online log parser (from IBM); streaming, fast, about 99% accurate on our data. No labels needed. |
| **pandas** | Data wrangling | The standard table library; fast to write and easy to read |
| **Parquet** (via pyarrow) | Storing processed data | Columnar and compressed; reading one column of millions of rows is fast. Much smaller than CSV. |
| **DuckDB** | Queries behind the dashboard | SQL directly on Parquet files with no database server. Analyses millions of rows in milliseconds on a laptop. |
| **scikit-learn** (Isolation Forest) | Unusual event mix | Unsupervised: it needs no labelled failures, which real companies rarely have. Fast and well understood. |
| **Robust statistics** (median and IQR z-scores) | Spike detection | Simple, explainable ("195 vs typical 0"), and not fooled by past spikes in the baseline |
| **Streamlit** | The website | A full interactive web app in pure Python; ideal for a data demo built in hours |
| **Plotly** | Charts | Interactive (hover shows exact values), clean and works inside Streamlit |
| **LightGBM** | Incident risk (Milestone 3) | Fast gradient-boosted trees that handle mixed, skewed features with little tuning; built-in per-feature contributions (SHAP values) give every prediction its reasons without extra libraries |
| **PyYAML** | Playbooks | Actions live in a readable file that operators can edit without touching code |
| **pytest** | 44 automated tests | Proves the core logic (parsing, detectors, linking, label hygiene, playbooks, Advisor routing and no look-ahead) works |

**The design idea to say out loud:** "Cheap, explainable statistics and ML do the heavy lifting on every line. The Advisor works on the few incidents already found, through tools, so it stays fast, cheap and checkable; an LLM (Claude) is optional on top. LogPulse can sit on top of an existing log tool such as Splunk; it doesn't replace it."

---

## Part 4: Questions judges are likely to ask

- **"Did you cheat with the labels?"** No. Labels are used only to grade results. Thresholds are learned on the first 30% of the timeline and every reported number comes from the other 70%.
- **"Why not just alert on ERROR lines?"**
  - On BGL, 65% of error lines aren't real incidents. LogPulse cuts false alarms by 59% and still catches 96% of incident windows.
  - On OpenStack, the faults produce no errors at all, so error alerts would miss everything.
- **"Where's CPU?"** Neither dataset contains CPU readings. OpenStack's vCPU and disk gauges are always 0 and memory is always 512 MB, so they can't explain anything. BGL only has hardware-health and memory-error events. Ask the Advisor "why is CPU high?" and it says exactly this, then points to the closest real signal.
- **"Is the Advisor just an LLM making things up?"** No. Every answer comes from tool output over the agents' files and lists its evidence. It runs fully offline with a rules engine; Claude is optional and uses the same tools.
- **"Does it work on any kind of log?"** Two levels. Any log: the Quick scan reads the format by itself, learns normal from the start of the file and flags unusual moments, no setup. Known systems (BGL, OpenStack): the full six agents with incidents, early warning, playbooks and measured accuracy. A new system moves up a level with one small adapter for its format.
- **"Does it work on new data, or only on data it trained on?"** The New logs page checks lines it has never seen without learning again. On the last 2.5 days of BGL it found 4 of 4 labelled incident periods with no false alarms, and its scores match the full analysis exactly for those windows.
- **"Could the replay cheat by looking ahead?"** Every tool filters to the replay time, and tests check it: no incident before it starts, no end while it's running, no log lines from later. The real outcome is only in the "grading only" section.
- **"What's weak?"** Predicting BGL incidents in advance. The Milestone 3 model is better than the Day 1 score and than chance (High risk = 1.65× the incident rate), but only slightly: most BGL failures give little notice in the logs. We show it as measured instead of hiding it.
- **"Is the confidence real?"** It's each playbook's hit rate on past incidents. On unseen incidents, High-confidence actions fit the real cause 18 of 18 times, Low 57%. The grading key is built automatically from the alert messages on the learning period, not by hand.
- **"Why not predict recovery time with ML?"** We tried; nothing known at the start predicted it better than one number. So we give the usual time and update it while the incident lasts, which halves the error for long incidents.
- **"Is the correlation just time-based?"** No. Two alerts must also share a place or a cause. That raises the same-cause rate from 64% to 78%.
- **"Does it work on other systems?"** Yes. Adding a dataset means writing one small adapter; everything else is shared.

---

## Suggested demo order (about 9 minutes)

1. **Overview:** the 3 numbers and the 6 steps.
2. **Logs:** one line, three stages.
3. **Anomalies:** open the first anomaly under "Look closer".
4. **Early warnings:** the warning patterns and the comparison with error-line alerting.
5. **Incidents:** open the first incident under "One incident, end to end": timeline, root cause, next best action, confidence, impact, recovery.
6. **Risk & actions:** the 1.65× number, then the "Does confidence mean something?" chart.
7. **Run it live (optional, 40 s):** switch to OpenStack, press **Run LogPulse on OpenStack** on the Overview, and talk over the cards as they turn green.
8. **New logs (optional, 20 s on OpenStack):** press **Check these logs** on the sample, then open "How good was this check?" to show it was never retrained and gives the same scores as the full analysis.
9. **Advisor:** press −30 min to show the High risk warning before the incident, then "Demo moment". Ask "What is happening right now?", "What should I do?", "How long until it recovers?", then "Why is CPU high?" (the honest answer). Open "What happened next".
10. **Report:** click Download.
11. Switch to **OpenStack**: Anomalies (4 faulty VMs, zero error messages), then Incidents (one VM traced across nova-api and nova-compute).
