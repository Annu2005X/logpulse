# LogPulse, explained simply

A guide to explaining the whole project: what it does, how the website works end to end, what each dataset is, how new logs are handled, which technology does each job, and **where every number on the website comes from**.

---

## 1. LogPulse in one sentence

**LogPulse reads computer log files, finds problems without being told what is wrong, groups them into incidents, warns before a crash, suggests the fix, and shows proof and measured accuracy for every answer.**

What is a log? Every computer system writes a diary line whenever something happens:

```
2006-01-02 07:35:38  R32-M1-N9  KERNEL  INFO  total of 1 ddr error(s) detected and corrected
   (when)             (where)   (who)  (level)  (what happened)
```

Big systems write millions of these lines. No human can read them all. LogPulse reads them for you.

---

## 2. The two datasets

Both come from **Loghub**, a public collection of real system logs used in research.

| | **BGL** | **OpenStack** |
|---|---|---|
| **What it is** | Logs of **Blue Gene/L**, a supercomputer at a US national lab | Logs of a **cloud platform** that creates virtual machines (VMs) |
| **Size** | **4,747,963 lines**, 215 days (June 2005 – January 2006) | **207,820 lines**, 3 runs, about 2.7 days |
| **True answers (labels)** | Every line is marked: `-` = normal, a word such as `KERNDTLB` = real alert | A list of the **4 VMs** that had injected faults |
| **How LogPulse looks at it** | In **5-minute time slices**: "is this moment strange?" | **Per VM**: "is this VM strange compared with healthy VMs?" |
| **Normal is learned from** | The **first 30%** of the timeline (until 7 August 2005) | The **2 healthy runs** (1,871 healthy VMs) |
| **Tested on** | The other **70%** (150 days), which it never learned from | The **faulty run** (198 VMs, 4 of them faulty) |

**Why two datasets?** They are very different: one huge, long-running supercomputer and one short cloud test. Working on both shows LogPulse is not built for one system only.

**Golden rule used everywhere:** the true answers (labels) are used **only to grade LogPulse**, never to help it find problems. LogPulse finds problems on its own, and then we check its work against the answer key.

---

## 3. The 6 agents

An **agent** is one program with one job. The 6 agents work like a factory line: each takes the previous agent's output as its input. **Only Agent 1 reads the raw log file.**

```
Raw log → [1 Ingest] → events → [2 Log Analysis] → anomalies → [3 Correlation] → incidents
        → [4 Prediction] → risk → [5 Recommendation] → actions
        → [6 Advisor] reads all of the above and answers questions
```

Simple example, a hospital:

| Agent | Hospital role | What it does |
|---|---|---|
| 1. Ingest and parse | Receptionist | Writes the patient's details into a clean form |
| 2. Log Analysis | Nurse | Spots anything unusual |
| 3. Correlation | Doctor | Groups symptoms into one illness |
| 4. Prediction | Doctor | "This could get worse in the next 2 hours" |
| 5. Recommendation | Doctor | Gives the treatment |
| 6. Advisor | Help desk | Answers your questions, with the medical records as proof |

The same 6 agents run **separately** on each dataset. Results never mix: they are saved in `data/processed/bgl/` and `data/processed/openstack/`.

### Agent 1: Ingest and parse (raw text → clean table)

| Step | What happens | Tech |
|---|---|---|
| 1. Split the line | A pattern cuts each line into time, machine, component, level and message. BGL and OpenStack each have their own pattern (an "adapter"). | Python **regex** |
| 2. Clean | Fixes the time, turns the level into a number (INFO = 1 … FATAL = 4), and **hides personal data** (IPs, user names, emails, passwords). | **pandas**, our PII masker |
| 3. Message types | Groups similar messages: "ddr error 1" and "ddr error 7" become one type, "ddr error <*>". BGL: 4.7 million lines become **528 types**. | **Drain3** |
| 4. Tag | Each type gets a category (memory, network, disk, job…), and important types are marked as key events. | Keyword rules (`taxonomy.py`) |
| 5. Count | Counts per time slice: lines, errors, each type, response times. | **pandas** |

Saved as fast **Parquet** files: `events`, `templates` (the message types) and `metrics` (the counts).

Speed trick: Drain only looks at **unique** messages, not all 4.7 million lines.

### Agent 2: Log Analysis (find the strange moments)

It learns normal **without labels**, then gives every time slice a **strangeness score** from 4 checks:

| Check | Looks for | Example |
|---|---|---|
| **Spike** | A number jumps or drops far from its usual level | Errors go from 2 to 200 |
| **Novelty** | Messages that are new or rare | A message never seen before |
| **Mix** | An unusual combination of messages (**Isolation Forest**, scikit-learn) | Normal messages, but in a strange mix |
| **Error rarity** | An error the system almost never produces | A rare kernel panic, as opposed to a daily harmless error |

The scores are added up. The **alert line** is set so that only the strangest **2%** of the learning period would cross it: for BGL that is a score of **4.27**. Above the line = anomaly. Flagged slices close together are merged into one **unusual period** (also called an episode).

For OpenStack, each VM's start-up steps are compared with **1,871 healthy VMs**. A VM is flagged when a step is far slower than normal (more than 4 standard deviations away).

### Agent 3: Correlation (group alerts into incidents)

Two unusual periods become **one incident** when they are:
- **close in time** (within 60 minutes), **and**
- share a **place** (same rack or node) **or** a **cause** (same rare error, same new pattern, same category).

The 60-minute rule was picked on the learning period only. Each incident gets a **root cause**, a **timeline** and the services involved. For OpenStack, one VM is followed across services through its **request IDs** (nova-api → nova-compute).

### Agent 4: Prediction (warn early)

Every quiet 5 minutes it asks: **"Will an incident start in the next 2 hours?"**

- **BGL:** a **LightGBM** model (gradient-boosted trees) uses only past information: scores, error trends, racks reporting errors, and warning patterns seen in the last 2 hours. It is **retrained every week on earlier weeks only** ("walk-forward"), so it never sees the future.
  - **High** = riskier than 99% of the previous week; **Medium** = riskier than 95%.
  - Every rating comes with its reasons (**SHAP** contributions: which signal pushed the risk up).
- **OpenStack:** only 4 faulty VMs, too few to train a model honestly. So risk = how unusual the VM is compared with healthy VMs (a percentile).

### Agent 5: Recommendation (what to do)

For every incident:
- **Actions:** from a **playbook** (`playbooks.yaml`) for the incident's category, in the order check → fix → prevent, filled with the incident's own details (which rack, node or VM).
- **Confidence:** High, Medium or Low, from visible evidence: a clear root-cause message, severity, detectors agreeing, a known warning pattern, and High risk just before.
- **Impact:** how many nodes, racks or VMs were hit, and whether it spread.
- **Expected recovery time:** the usual duration of earlier incidents of the same kind, updated while the incident lasts.

### Agent 6: Advisor (the chat)

You ask in plain words ("what's wrong?", "why?", "what should I do?", "is it getting worse?"), and it answers with **proof**: the exact log lines, numbers and steps.
- It has **8 tools** (system status, incident details, log search, risk, and so on). A rules engine picks the right tool for the question.
- **Replay:** you choose a time, and it answers using **only what was known at that moment**.
- **Optional Claude:** if the `anthropic` package and a key are set, Claude can phrase the answers. If not, the rules engine answers on its own (that's the default).

---

## 4. The website, end to end

**Tech:** **Streamlit** (the website, written in Python), **Plotly** (charts), **DuckDB** (fast queries and log search on the Parquet files), Bosch-style colours.

**How a page gets its numbers:**
1. The agents have already written their results into files: JSON reports plus Parquet tables.
2. When you open a page, the website **reads those files** and shows them. It does not recalculate.
3. The **BGL / OpenStack** switch at the top right chooses which folder is read.

**The Run LogPulse button (Overview page):**
1. The website starts the 6 agents in the background on the raw logs.
2. The agent cards turn blue (working) and then green (done), with a progress bar. OpenStack takes about 40 s, BGL about 4 minutes.
3. Results go to a **staging** folder first. They replace the old results **only if every agent succeeds**, so a failed run can never break the website.
4. The page reloads. The numbers stay the same, because LogPulse is **deterministic**: same input, same answer.

### The pages

| Page | What it shows | Comes from |
|---|---|---|
| **Overview** | Headline numbers, the 6 steps, the Run button, how the agents pass work along, one incident traced through all 6 agents | All agents |
| **Logs** | The raw logs made readable: one line traced through parsing, volume over time, message types, search | Agent 1 |
| **Anomalies** | The strangeness score over time, the alert line, the unusual periods and why each was flagged | Agent 2 |
| **Early warnings** | Messages that tend to appear **before** incidents, and LogPulse versus "alert on every error line" | Agent 2 |
| **Incidents** | Alerts grouped into incidents, each with root cause, timeline, services, actions, confidence, impact and recovery | Agents 3 + 5 |
| **Risk & actions** | Risk for the next 2 hours, with reasons, and how good the actions are | Agents 4 + 5 |
| **Advisor** | The chat with proof, and replay ("what did LogPulse know at 16:40?") | Agent 6 |
| **New logs** | Check logs LogPulse never saw: **Full check** (BGL / OpenStack) or **Quick scan** (any system) | Agents 1–5 / quick scan |
| **Report** | Everything on one page, downloadable as Markdown | All |

---

## 5. Where every number comes from

**Two important words:**
- **Learning part / unseen part:** BGL's first 30% is the learning part; the other 70% (150 days) is unseen. **All accuracy numbers are measured on the unseen part only.**
- **Labelled incident:** a stretch of time where the true answers show alerts. Alert slices less than 15 minutes apart count as one incident. Used only for grading.

### 5.1 Overview page

**BGL**

| Number on screen | How we got it |
|---|---|
| **4.7M log lines read** | Agent 1 counts the lines in `BGL.log`: 4,747,963. |
| **528 distinct event types** | Drain3 grouped the messages into 528 types. |
| **98% of incidents flagged** (518 of 529) | Of the 529 labelled incidents in the unseen part, 518 had at least one LogPulse alert **during the incident or in the 2 hours before it**. |
| **59% fewer false alarms** | Over all unseen 5-minute slices, the simple rule "alert on any error line" gives **704** false alarms. LogPulse gives **288**. 1 − 288/704 = 59%. |

**OpenStack**

| Number on screen | How we got it |
|---|---|
| **208k log lines read** | 207,820 lines in the 3 runs. |
| **71 distinct event types** | Drain3 types. |
| **4 of 4 faulty VMs found** | All 4 faulty VMs were flagged, ranked 1st, 2nd, 3rd and 4th most unusual among the 198 VMs in the faulty run. |
| **1 false alarm** | 5 VMs flagged in total: 4 truly faulty, 1 healthy, out of 194 healthy VMs. |

### 5.2 Logs page

| Number | BGL | OpenStack | How we got it |
|---|---|---|---|
| **% of lines parsed** | 100% (10 malformed) | 100% (0 malformed) | Lines the regex could split ÷ all lines. Broken lines are kept aside, not thrown away. |
| **Event types** | 528, **8,992× fewer** than raw lines | 71, **2,927× fewer** | Lines ÷ types: 4,747,963 / 528 ≈ 8,992. |
| **Parsing accuracy** | **99%** (99.45%) | **100%** | Loghub publishes a 2,000-line sample where **humans** marked the correct type of every line. We parse the same sample and check how many lines we group the same way they did. |

### 5.3 Anomalies page

**BGL**

| Number | How we got it |
|---|---|
| **607 unusual periods in 150 days of unseen logs** | Agent 2 flagged 798 periods in total; 607 of them are in the unseen part. |
| **98% of incidents flagged** | Same as the Overview: 518 of 529. |
| **72% of alerts were real (vs 52% for "any error line")** | Of all unseen 5-minute slices LogPulse flagged, 72% contain a real labelled alert (742 right, 288 wrong). The "any error line" rule: 52%. This is called **precision**. |
| **25 high-severity periods (+425 medium, 157 low)** | **High** = peak score at least 1.6× the alert line, or 3+ of the 4 checks fired. **Medium** = at least 1.25× the alert line, or 2 checks fired. Otherwise **Low**. These are the counts for the 607 unseen periods. |
| **Alert line 4.27** (dashed line on the chart) | The score that only the strangest 2% of the learning part crosses (98th percentile). |

Also on the page: LogPulse catches **96%** of the real alert slices (742 of 771). This is called **recall**.

**OpenStack**

| Number | How we got it |
|---|---|
| **4 of 4 faulty VMs found, ranked 1, 2, 3, 4** | VMs sorted by strangeness score; the 4 faulty ones are at the very top. |
| **1 false alarm among 194 healthy VMs** | As on the Overview. |
| **0.3% false alarm rate on the healthy runs** | We run the same check on the 1,871 healthy VMs: about 5 (0.27%) would be flagged. |

### 5.4 Early warnings page

**BGL**

| Number | How we got it |
|---|---|
| **9% of incidents warned in advance (5% by chance)** | 46 of 529 incidents had a LogPulse alert in a **quiet** slice (no incident going on) up to 2 hours **before** they started. "By chance" = the same question asked at random quiet moments with no incident near: 5%. So LogPulse is better than chance, though modest. |
| **75 min median warning time** | For those 46 incidents, the middle value of "incident start minus first warning". |
| **6 of 12 warning patterns hold up** | On the learning part, LogPulse found 12 message types that tend to appear before incidents. On unseen data, 6 of them still make an incident **at least 1.5× more likely** within 2 hours. This is called **lift**: 1× = no better than chance. |
| **"Better alerts than any error line" chart** | The same precision and recall comparison as on the Anomalies page. |

**OpenStack**

| Number | How we got it |
|---|---|
| **4 of 4 faulty VMs warned early** | Each faulty VM was flagged **while it was still starting up**. |
| **30 s median warning time** | Time from the first warning to the end of that VM's start-up (median 29.6 s). |
| **0.3% false alarm rate** | Same as the Anomalies page. |

### 5.5 Incidents page

**BGL**

| Number | How we got it |
|---|---|
| **607 alerts grouped into 464 incidents** | Agent 3 merged the 607 unseen unusual periods into 464 incidents. |
| **1.31× fewer items to look at** | 607 ÷ 464 = 1.31. |
| **78% of merges share the same cause (vs 64% by time alone)** | When Agent 3 merges two alerts, we check the true answers: in 78% of the merges both alerts really have the same cause. A simpler rule, "merge if close in time", gets 64%. So using place and cause makes the grouping better. |
| **13 incidents spread DISCOVERY → HARDWARE** | The most common path between components, counted over the incidents. |

**OpenStack**

| Number | How we got it |
|---|---|
| **5 slow VMs followed across services** | 5 VM incidents, one per flagged VM. |
| **4 of 4 faulty VMs traced end to end** | Each faulty VM followed through its request IDs from nova-api to nova-compute. |
| **2 services linked per VM** | nova-api → nova-compute. |

**Inside one incident** (the three numbers under "What to do"):

| Number | How we got it |
|---|---|
| **Confidence (High / Medium / Low)** | Points for visible evidence: a clear root-cause message, high severity, several detectors agreeing, a known warning pattern, High risk just before. More evidence = higher confidence. |
| **Impact** | Counts the nodes, racks or VMs hit and the share of the system, and whether it spread. |
| **Expected recovery** | The **median** duration of earlier incidents of the same category in the learning part. If the incident is still going, the estimate is updated ("if still active after 15 min, expect about X in total"). |

### 5.6 Risk & actions page

**BGL**

| Number | How we got it |
|---|---|
| **1.65× incident rate after High risk (32% vs 19%)** | On unseen quiet slices: after a **High** rating, an incident started within 2 hours **32%** of the time. On average, at any quiet slice, it is **19%**. 32 ÷ 19 = 1.65×. |
| **0.25 ranking quality (vs 0.21 Day 1 score, 0.19 chance)** | **Average precision**: how well risky moments are ranked above safe ones, scored from 0 to 1. LightGBM 0.247, the Day 1 anomaly score 0.209, random guessing 0.193. A real but modest gain. We say so openly, because BGL incidents are frequent and sudden. |
| **100% of High-confidence actions fit the cause (18 incidents), vs 57% for Low (269)** | For incidents with true answers, we check whether the chosen playbook matches the real cause. High confidence: 18 of 18. Low: 57%. So the confidence level means something. |

How the comparison table is built:
- **Model:** the unseen part is the last 35% of the timeline. Each week there is scored by a model trained only on earlier weeks.
- **Playbook match:** each true alert type, such as `KERNDTLB`, is linked **automatically** to a category, using the learning part. Nothing was mapped by hand.

**OpenStack**

| Number | How we got it |
|---|---|
| **4 of 5 High-risk VMs are faulty** | 5 VMs rated High; 4 of them are the faulty ones. 2 more rated Medium, none faulty. |
| **0.1% of healthy VMs rated High** | The same rule applied to the 1,871 healthy VMs. |
| **30 s known before start-up ends** | Median warning time, as on the Early warnings page. |

Also measured (on the Report page and in the files):
- **Playbook coverage:** 99% of the 464 unseen BGL incidents get a specific playbook; the rest get "escalate".
- **Recovery estimate:** 59% of incidents finished within the "usual" time, and 92% within the "1 in 10" time.

### 5.7 Advisor page

At the chosen replay time, the three numbers are:

| Number | How we got it |
|---|---|
| **Anomaly score** (+ alert line, alerts in the last hour) | Agent 2's score for that 5-minute slice, compared with the alert line (4.27 for BGL). |
| **Incident in progress** | An incident from Agent 3 that had **started** by that time. Its end is hidden if it lies in the future. |
| **Risk of an incident in the next 2 h** | Agent 4's band for that slice, plus how often that band was really followed by an incident (measured). |

**Demo moment (BGL):** incident **I0460**, a job kill on 8 November 2005 at 17:25. LogPulse rated High risk at **16:40**, **45 minutes before**. The moment was picked **without looking at labels**: the rule prefers High risk before the incident, then severity, then confidence.

**Advisor self-test:** 12 standard questions per dataset. **12 of 12** reached the right tool, and **12 of 12** answers came with evidence.

### 5.8 New logs page: Full check

| Number | BGL sample | OpenStack sample | How we got it |
|---|---|---|---|
| Lines checked | **2,403** (2–4 January 2006) | **18,434** (the faulty run) | The sample file's lines |
| Incidents found | **4** | **5** VM incidents | Agents 2–5 run on the new lines only |
| Grade | **4 of 4** labelled incident periods found, **0** false alarms | **4 of 4** faulty VMs, **1** false alarm | Compared with the true answers in the file |
| Risk | 0 High, **27 Medium** of 584 slices | – | Saved prediction model, **not retrained** |
| **Consistency** | Score difference vs the full run: **0** | 0 | We compare each slice's score with the full run's score for the same slice. They are identical, which proves nothing looks ahead. |

### 5.9 New logs page: Quick scan

| Number | How we got it |
|---|---|
| **Unusual periods** | Time slices flagged, merged when next to each other. |
| **Problem lines** | Lines containing words like error, fail, fatal, denied, exception or timeout, in the checked part. |
| **New message types** | Types that never appeared in the first 30% of the file (the learning part). |

The slice size is chosen automatically, so a file has about 60–120 slices (10 s for Thunderbird, 12 h for Linux).

A slice is flagged for any of these:
- **Burst:** at least 3 problem lines, and more than both the usual level and the highest seen while learning.
- **New problem message:** a problem message type never seen while learning.
- **Volume jump:** more than twice the usual number of lines, and more than seen while learning.
- **Silence:** no lines at all, when there are usually 10 or more.

---

## 6. New logs: how LogPulse handles them

### Full check (BGL / OpenStack)

1. **Read:** the new file must be in the same format. If more than half the lines can't be read, it's refused ("This does not look like BGL logs").
2. **Match message types:** each message is matched to a known type; anything that fits none becomes a **new type**.
3. **Kept fixed:** the learning period, the alert line, the message types, the prediction model and the playbooks. **Nothing is learned again.**
4. **Agents 2–5 run** on the new lines; the steps turn green on the page.
5. **Results:** incidents, risk, actions, plus a grade if the file has true answers.

**Why keep a slice aside (the built-in sample)?** BGL is old, and no new BGL logs will ever arrive. To prove LogPulse works on future logs, we **hid the last 3 days** and let LogPulse learn only from the days before, like a hidden exam. It found **4 of 4** real problems with **0** false alarms.

**Sample versus upload:** checked in exactly the same way. The sample has true answers, so it can be graded. An upload (for example tomorrow's real logs) usually has no answers.

**Refused on purpose:**
- **Logs it already learned from:** Loghub's `BGL_2k.log` starts in June 2005, inside the learning period. Loghub's `OpenStack_2k.log` is a copy of a healthy run. Refusing these shows LogPulse doesn't cheat.
- **Another system's format:** for example Thunderbird, Linux or Apache. These go to the Quick scan instead.

### Quick scan (any other system)

1. **Finds the time format by itself:** ISO, syslog, Apache, HDFS, Unix time and BGL.
2. **Groups messages into types** with Drain3.
3. **Learns normal from the first 30% of the file.**
4. **Flags** bursts of problem lines, new problem messages, volume jumps and silence.
5. **Shows** a chart, the unusual periods with reasons and example lines (personal data masked), and the new message types.

**Results on Loghub files from other systems:**

| File | Format found | What it found |
|---|---|---|
| Linux | syslog | 6 periods; the biggest is a burst of "Authentication failed … Permission denied", which looks like a login attack |
| Thunderbird | Unix time + local time | 2 periods; disk failure "ide0: Wait for ready failed" at 12:10 |
| Apache | Apache | 1 period: 2 new problem message types |
| HDFS | HDFS | 6 periods, mostly volume jumps |
| OpenStack (healthy) | ISO | Nothing flagged, which is correct |

**Honest limits:** no incidents, prediction or playbooks, and no accuracy number unless the file carries labels. The flags are unusual moments worth a look, not confirmed incidents.

### If the log format changes in future

- **Only the reader in Agent 1 depends on the format.** A new format needs **one small adapter** (a regex plus one config entry, about 30 lines). Agents 2–6 don't change.
- **LogPulse notices a format change itself:** it refuses the file instead of giving wrong answers.
- **Then let it relearn normal** on the new logs, with no manual labelling.
- **Future ideas:**
  - patterns in a settings file (YAML) instead of code;
  - auto-detection, as the Quick scan already does;
  - **Claude writes the adapter** from 20 sample lines, used only if it reads more than 95% of lines correctly.

---

## 7. Tech stack: who does what

| Action | Technology |
|---|---|
| Programming language | **Python 3** |
| Split each log line into fields | **regex** (Python `re`) |
| Tables, counting, time slices | **pandas**, **NumPy** |
| Group messages into types | **Drain3** |
| Hide personal data | Our own PII masker (regex rules) |
| Store data fast and small | **Parquet** (via **pyarrow**) |
| Fast queries and log search | **DuckDB** |
| Find unusual message mixes | **scikit-learn** – Isolation Forest |
| Spikes, rarity, thresholds | Statistics: median, MAD, percentiles |
| Predict risk | **LightGBM** (retrained weekly) |
| Explain each prediction | **SHAP** values (LightGBM `pred_contrib`) |
| Fix playbooks | **YAML** (`playbooks.yaml`, read with **PyYAML**) |
| Advisor chat | Rules engine with 8 tools; optional **Claude** (`claude-opus-5-5`, off by default) |
| Website | **Streamlit** |
| Charts | **Plotly** |
| Run all agents in order | Our orchestrator `logpulse/run.py` |
| Tests | **pytest**: 57 tests pass |

---

## 8. LogPulse versus big tools like Dynatrace

We don't claim to beat Dynatrace overall. It is a mature product for live, modern cloud systems.

**Where LogPulse is stronger:**
- **No install:** it needs only the log files, which suits old machines, factory equipment and closed networks.
- **Works on past logs:** you can investigate last month's crash.
- **Shows measured accuracy:** for example 4 of 4 found and 0 false alarms.
- **Proof for every answer:** the exact lines and numbers behind it.
- **Data stays private:** it runs locally, and personal data is masked.
- **Free, open-source tools.**
- **Replay:** "what did we know at 16:40?"

**Where Dynatrace is stronger:**
- live monitoring of whole companies;
- metrics and traces as well as logs;
- an automatic live map of how services connect;
- automatic fixes;
- very large scale.

**Positioning:** "LogPulse covers what agent-based tools can't reach: systems where all you have is log files. That fits Bosch's factory and embedded world."

---

## 9. Quick answers for judges

- **"Do you use the labels to find problems?"** No. Labels are only for grading. Normal is learned from the first 30% without labels, and all scores are measured on the other 70%.
- **"Does it work on data it never saw?"** Yes. The last 3 days of BGL were held back: 4 of 4 found, 0 false alarms. The scores are identical to the full run, which proves nothing looks ahead.
- **"How early does it warn?"** On average, 1.65× more incidents follow a High rating than an average moment. A real job crash was rated High **45 minutes** before it. OpenStack faulty VMs were flagged a median **30 seconds** before their start-up finished.
- **"Why is the prediction gain modest?"** BGL incidents are frequent and sudden. We show the measured gain rather than an inflated one.
- **"Does it work on any log?"** Two levels:
  - **any log:** the Quick scan, no setup;
  - **known systems:** the full 6 agents with measured accuracy.

  A new system needs one small adapter.
- **"Is there CPU data?"** Neither dataset has CPU readings. The Advisor says so and points to the closest real signal: API response time for OpenStack, memory errors for BGL.
- **"Is it repeatable?"** Yes. The same input gives the same numbers every run, and 57 automated tests pass.

---

## 10. Small glossary

| Word | Meaning |
|---|---|
| **Log line / event** | One diary line written by the system |
| **Message type (template)** | A group of similar messages, e.g. "ddr error <*>" |
| **Time slice (window)** | A short block of time: 5 minutes for BGL, 1 minute for OpenStack |
| **Anomaly / unusual period** | A time slice, or a run of them, that looks unlike normal |
| **Alert line (threshold)** | The score above which LogPulse raises an alert |
| **Incident** | Related anomalies with one cause, grouped together |
| **Labels / true answers** | The answer key in the dataset, used only for grading |
| **Learning part / unseen part** | The data LogPulse learned from, and the data it is tested on |
| **Precision** | Of the alerts raised, how many were real |
| **Recall** | Of the real problems, how many were caught |
| **Lift** | How many times more likely something is than average (1× = chance) |
| **Average precision** | One score from 0 to 1 for how well risky moments are ranked above safe ones |
| **Median** | The middle value |
| **Playbook** | A list of steps to check, fix and prevent one kind of problem |
| **Walk-forward** | Retrain every week using only earlier weeks, so the model never sees the future |
