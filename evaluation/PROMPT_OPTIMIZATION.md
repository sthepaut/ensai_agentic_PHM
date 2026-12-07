# Prompt optimization for the LLM agent (qwen3:8b)

Notebook: [`notebooks/02_prompt_optimization.ipynb`](../notebooks/02_prompt_optimization.ipynb)
Results: [`evaluation/results/prompt_optimization/`](results/prompt_optimization/)
Run date: 2026-12-06. Model: `qwen3:8b` (Ollama, thinking mode off, temperature 0).

## Summary

- We compared **7 system prompts** (P0 = original, P1-P6 add one instruction block each)
  on **6 development engines** (2 normal, 2 HPC fouling, 2 sensor drift) at decision time
  t = 250: **42 agent runs, about 4 h of computation**.
- Before the prompts could be compared, three **agent/tool problems** had to be fixed,
  because they made the model loop or answer from the wrong data whatever the prompt
  (section 3). These fixes changed the behaviour more than any prompt did.
- **Decisions.** In 42 runs qwen3:8b **never recommended an engine inspection or a sensor
  check**: it only chooses between *continue monitoring* and *intensify monitoring*.
  The prompts only move the normal engines between these two answers.
  Best decisions: P2 (read data) and P5 (no hallucination), 2 correct / 3 acceptable / 1 wrong.
  With 6 engines one run is 17 points: the differences between prompts are not significant.
- **Reading the data / using all tools.** After the tool fixes, **every prompt (P0 included)
  read both the oldest and the most recent window with all three tools in 100 % of the runs**.
- **Adaptive reading.** Only the prompts that ask for it (P4-P6) read an intermediate window,
  in 1 or 2 runs out of 6, and the window is **always 125-155: the example written in the
  prompt** ("around timestep 125"), not a window chosen from the data.
- **Hallucination.** No timestep after the decision time was ever mentioned. 4 of the 220
  checked numbers were not supported by the tool results; all 4 are wrong
  minimum/maximum/mean values of a window (the model reads 30-row tables and mis-reads
  the extremes).
- **Critical documents.** No conclusion cited a document, even with P6, which explicitly
  asks for it.
- **Longer prompts are less robust.** P6 (the longest) is the only prompt with a run that
  never answered (63 tool calls, 21.5 min, context full).

Follow-up (section 5): on 6 random engines P0 and P5 score the same, the threshold rule
given as a tool is copied by the agent in 11 of 12 runs, and thinking mode is 5x slower
without better answers.

Recommended prompt for now: **P5** (best decisions with P2, more numbers given with fewer
unsupported ones, short runs). The main gains to expect next are from the tools (window
statistics instead of raw rows) and from more test cases, not from longer prompts (section 8).

## 1. Goal and set-up

Improvement axes requested for the prompt:

1. Improve the instructions.
2. Make sure the agent reads the data.
3. Make sure all tools are used.
4. Read / decide to read additional observations based on previous results.
5. Do not hallucinate.
6. Mention the critical documents.

Everything except the system prompt is fixed:

| Item | Value |
|---|---|
| Model | `qwen3:8b` via Ollama 0.40, `think=False`, temperature 0 |
| Context window | 32 768 tokens (16 384 overflowed, see 3.2) |
| Recursion limit | 40 LangGraph steps (about 19 tool rounds) |
| Tools | `lire_observations`, `estimer_sante`, `calculer_marge` (max 30 timesteps per call, history cut at t) |
| Documents | the 7 files of `docs/` appended to every system prompt |
| User question | the same for all prompts (`agent.QUESTION`) |
| Engines | development trajectories 0, 3 (normal), 1, 4 (fouling, onsets 169 and 119), 2, 5 (sensor drift, onsets 114 and 100) |
| Decision time | t = 250 |
| Hardware | laptop, NVIDIA RTX 1000 Ada 6 GB: the model does not fit in VRAM, 40-53 % runs on the CPU |

The test trajectories (200-299) were not used.

## 2. What is measured

Everything is computed automatically from the traces (tool calls, tool results, final
answer). Labels are used only for the decision score.

| Axis | Metric | Definition |
|---|---|---|
| Decision | `correct`, `acceptable`, `wrong`, `no_answer` | expected action: normal or before the event = continue monitoring; fouling = engine inspection; sensor drift = sensor check; *intensify monitoring* = acceptable in every case (provisional rule, as for the baseline) |
| Format | `format` | the answer ends with `RECOMMENDATION: ...` |
| Reads the data | `lit_donnees` | `lire_observations` succeeded on the oldest window (starts ≤ 29) **and** on a recent one (ends ≥ t-5) |
| All tools | `tous_outils` | each of the 3 tools returned at least one result |
| Adaptive reading | `lecture_adaptative`, `fenetres` | a window strictly between the oldest and the most recent one was read; number of distinct windows |
| Efficiency | `appels`, `appels_repetes`, `erreurs_outils` | tool calls, calls identical to an earlier one, calls answered by `TOOL ERROR` |
| Hallucination | `nombres_non_appuyes`, `timesteps_futurs` | decimal numbers of the conclusion that match neither a tool value nor a window statistic (mean, median, min, max, range, difference of two window means), at the precision written; timesteps > t mentioned |
| Documents | `docs_critiques` | number of `04_`, `05_`, `06_` documents cited by file name |
| Cost | `duree_min`, `tokens_max` | wall-clock time, largest prompt sent to the model |

Limits of the automatic checks:
- The grounding check verifies that a number **exists** in the tool results (or is a window
  statistic), not that the sentence around it is correct: a real value presented as the
  maximum when it is not is still counted as supported. With random numbers it wrongly
  accepts 3 % (values 0-200, 2 decimals), 10 % (values in the margin range) and up to 38 %
  (small 4-decimal values such as health deltas).
- Integers ≤ t are not checked (they may be timesteps or counts).
- One run per (prompt, engine): run-to-run variability is not measured.

## 3. Agent and tool problems found (fixed for all prompts)

These problems were found with the original runs (9 November) and three test runs of P6 on
engine 4 before the full experiment. They are not prompt problems: they affected every prompt,
so they were fixed in `src/ensai_agentic_student/agent.py` before the comparison.

### 3.1 The original agent never read the recent data

Original P0 runs of 9 November (16k context, JSON tool output), 6 engines:

- Every run first asked for the window **250-279, after the decision time**
  ("Windows contain at most 30 timesteps" made it start a window at t). The tool answered
  `Window outside the authorized history [0, 250]`, without saying what to ask instead.
- The model then **repeated the same 6 calls** (15 calls per run, only 2 distinct windows,
  9 repeated calls, 6 tool errors) and concluded from **window 0-29 only**.
- Decisions: 2 correct, 2 acceptable, 2 wrong. **Both fouling engines got
  *continue monitoring***: the agent judged them on flights 0-29, before the fault started
  (onsets 119 and 169).

**Fix:** tool errors now say how to correct the call, e.g.
`Window 250-279 is outside the authorized history [0, 250]. For example use debut=221, fin=250.`
In the final runs P0 still asks for 250-279 first (3 errors per run), but corrects itself at
the next step: it read the recent window in 6/6 runs and no fouling engine got
*continue monitoring* any more (1 correct, 5 acceptable, 0 wrong).

### 3.2 Context overflow: the model forgot its instructions and looped

Test 1 (P6, engine 4, 16 384-token context, JSON output): **120 tool calls in 18 min,
no answer**: the same 6 calls (oldest + recent window × 3 tools) repeated 20 times until the
recursion limit.

Cause: tool results were JSON records (every column name repeated on every row):
one window for the three tools is about 15 800 characters, more than 5 000 tokens of digits.
With the system prompt and documents (about 4 700 tokens), **the first round of 6 calls
(two windows) already brought the conversation to the 16 384-token limit** (Ollama reported
13 854 prompt tokens, i.e. after truncation). Ollama then silently drops the start of the conversation,
system prompt included: the model no longer knows it has already called the tools and calls
them again.

**Fixes:**
- Tool output in **CSV with 6 significant digits** (column names once): about 5 800 characters
  per window for the three tools (÷ 2.7).
- **Repeat guard**: a second call with the same tool and the same window returns
  `... already returned the window 0-29 earlier in this conversation. Reuse that result`
  instead of the data again, so repeated calls no longer fill the context.
- Context window raised to **32 768 tokens** (qwen3:8b supports 40 960). The larger cache
  moves more of the model to the CPU (53 % instead of 39 %).

### 3.3 Off-by-one windows: the model repeated a failing call 18 times

Test 2 (after 3.2): the model correctly read the oldest and recent windows, then chose an
intermediate window **125-155, which is 31 timesteps**. The error said only
`Request at most 30 timesteps per call`. The model sent exactly the same call
**18 times** (63 calls, 12 min, no answer;
trace `results/prompt_optimization/dev_runs/test2_P6_engine4_off_by_one_loop.jsonl`).

**Fixes:**
- Actionable error: `Window 125-155 contains 31 timesteps (both ends included); the maximum is 30. Use fin = debut + 29, for example debut=125, fin=154.`
- In the prompts (P1-P6): "always use fin = debut + 29".

After the fix the model corrects itself after one error, but **still makes the mistake on
every new intermediate window** (125-155, 155-185, 185-215, ...): one wasted round each time.

Test 3 with all fixes: 6 calls, 6.7 min, no error, *intensify monitoring*, 20 numbers quoted,
all supported (`dev_runs/test3_P6_engine4_after_fixes.jsonl`).

### 3.4 Evaluation problems (fixed in the notebook)

- **Results arrive out of order** when the model makes parallel calls, so pairing calls and
  results by position was wrong (a failed 250-279 call was counted as a successful read).
  The window actually read is now taken from the timesteps contained in each result, and the
  agent now stores the call id of each result.
- **The first grounding check was far too lenient**: it accepted any difference between two
  tool values. With about 1 000 values per run, **90 % of random numbers passed**, so the first
  summary showed 0 % unsupported numbers for every prompt. It now accepts only tool values and
  per-window statistics (see section 2).
- The number parser missed scientific notation with a `+` (`1.3676e+06`) and thousands
  separators (`34,900`), which created false alarms. Fixed.

## 4. The prompts and how the answers changed

The prompts are cumulative: each one adds one block to the previous one. Full texts in the
appendix. Figures are means over the 6 engines.

### P0_original (reference)

Current `agent.prompt_systeme`: role, decision timestep, "windows contain at most 30
timesteps", "distinguish findings, hypotheses and recommendations; cite your sources",
required final line.

- Reads both windows with all tools in 6/6 runs (thanks to the actionable errors), but always
  asks for 250-279 first: **3 tool errors per run**, 9 calls, 5.1 min.
- Decisions: 1 correct, **5 acceptable, 0 wrong**: *intensify monitoring* everywhere except
  engine 0.
- Conclusions are structured (Scope, Quality, Findings, ... as asked in document 06) but never
  say what was not examined. On fouling engine 4 the main hypothesis blames the wrong
  component: *"gradual aging of the engine, particularly in the LP turbine"*.

### P1_instructions — improve the instructions

Adds: explicit allowed history (0 to t), the exact oldest and most recent windows,
`fin = debut + 29`, "do not repeat a call", work order (gather, compare, weigh, decide),
required sections.

- **Window errors disappear** (no more 250-279): the explicit windows are followed.
- But in **6/6 runs the model re-sends the whole first round** (6 identical calls) right after
  receiving the results, although the prompt forbids it. The repeat guard refuses them
  (6 repeated calls per run, 12 calls, 6.3 min). Without the guard this would double the
  context, as in 3.2.
- Decisions: 0 correct, 5 acceptable, **1 wrong** (sensor drift engine 5: *continue monitoring*).
- Longest conclusions (3 350 characters vs 2 500 for P0); the "Additional information"
  section now says what is missing in 5/6 runs (0/6 for P0).

### P2_read_data — make sure it reads the data

Adds: read the oldest and the most recent windows with `lire_observations` before any
analysis, check `usable`, compare operating conditions before interpreting a change,
never conclude without data.

- **Most efficient prompt**: 6.7 calls, 0.7 repeat, 0.7 error, **4.9 min** (fastest).
  The first-round duplication of P1 almost disappears.
- Decisions: **2 correct** (both normal engines: *continue monitoring*), 3 acceptable,
  1 wrong (fouling engine 4: *continue monitoring*).
- Answers are less alarmist: the model accepts "normal ageing" more often, which helps on
  normal engines but misses fouling engine 4 (*"variations ... likely due to normal operating
  conditions and gradual aging"*).
- 1 unsupported number (engine 5: recent margin "9.99 K to 19.99 K"; real range 9.93-23.05 K).

### P3_all_tools — make sure all tools are used

Adds: one line per tool with its purpose, "call each of them at least on the oldest and on
the most recent window; a conclusion that does not use all the tools is incomplete".

- No effect on tool use (already 100 % with P0-P2).
- **The first-round duplication of P1 comes back** (6 repeated calls in every run, 12.3 calls,
  5.8 min).
- Decisions: 0 correct, 5 acceptable, 1 wrong (fouling engine 4). Both normal engines go back
  to *intensify monitoring*.

### P4_adaptive — decide what to read next

Adds: look for where a change started, read intermediate windows "for example around timestep
125" and narrow down, test the drift hypothesis with more windows, state why before each extra
call, stop when more data would not change the decision.

- **First prompt with adaptive reading: 2/6 runs** (engines 4 and 5) read a third window.
- In both runs the window is **125-155 = the example given in the prompt**, again 31 timesteps
  (one error, then 125-154). The model copies the example instead of choosing from the data;
  it never narrowed down further.
- Reading more did not help: engine 4 (fouling, onset 119, so 125-154 is already after the
  onset) is still *continue monitoring*. 8.8 min and 21 000 tokens for that run.
- Decisions: 1 correct, 4 acceptable, 1 wrong. Mean 7.7 calls, 5.5 min.
- 2 unsupported numbers (engine 0: oldest-window margin "average of around 25.5 K",
  real mean 26.43 K, and max "30.94 K", real max 32.33 K).

### P5_no_hallucination — do not hallucinate

Adds: every number must come from a tool result with its timestep and tool; say what was not
examined; never mention timesteps after t; no invented tools or probabilities; cautious
recommendation if evidence is insufficient.

- **Best decisions (tie with P2): 2 correct, 3 acceptable, 1 wrong** (fouling engine 4 again).
- **Most quantitative answers**: 66 numbers checked over the 6 runs (11-40 for the other
  prompts), **1 unsupported** (engine 5: same "19.93 K" maximum error as P2).
- The model does **not** follow "give the timestep(s) and the tool": tool names appear in
  0/6 conclusions.
- Adaptive reading in 1/6 runs (engine 4, window 125-154 again). 7 calls, 5.1 min.

### P6_critical_docs — mention the critical documents

Adds: the three critical documents (04 scenarios, 05 tools, 06 decisions) with what each
contains, and "cite them by file name in the conclusion, e.g. [04_scenarios_and_diagnostics.md]".

- **Documents cited: 0/6.** The instruction is ignored completely (no file name, not even the
  word "document").
- **Only prompt with a failed run**: normal engine 3, 63 calls, 21.5 min, context full
  (32 593 tokens), recursion limit reached, no answer. It read 4 intermediate windows
  (125, 155, 185, 215: each first requested with 31 timesteps), then asked for window 0-29
  ten more times: the guard refused the repeats but the model kept looping.
- Shortest conclusions (1 900 characters); 5/6 have the required sections.
- Best reasoning on fouling engine 4: the only prompt whose main hypothesis is the right one,
  *"a gradual degradation in the HP compressor efficiency and corrected flow, which is
  consistent with ... HP compressor fouling"*. **But the recommendation stays *intensify
  monitoring***, not an engine inspection.
- Decisions: 0 correct, 4 acceptable, 1 wrong (sensor drift engine 5: *continue monitoring*),
  1 no answer. 16.2 calls and 7.9 min on average (the failed run included).

## 5. Results

### Summary per prompt (6 engines each)

| Prompt | Correct | Correct or acceptable | Format | Reads data | All tools | Adaptive | Calls | Repeated | Tool errors | Unsupported numbers | Docs cited | Minutes | Max tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0_original | 1/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0/6 | 9.0 | 0.0 | 3.0 | 0/40 | 0 | 5.1 | 14 992 |
| P1_instructions | 0/6 | 5/6 | 6/6 | 6/6 | 6/6 | 0/6 | 12.0 | 6.0 | 6.0 | 0/16 | 0 | 6.3 | 15 343 |
| P2_read_data | **2/6** | 5/6 | 6/6 | 6/6 | 6/6 | 0/6 | 6.7 | 0.7 | 0.7 | 1/29 | 0 | **4.9** | 15 119 |
| P3_all_tools | 0/6 | 5/6 | 6/6 | 6/6 | 6/6 | 0/6 | 12.3 | 6.0 | 6.3 | 0/19 | 0 | 5.8 | 15 607 |
| P4_adaptive | 1/6 | 5/6 | 6/6 | 6/6 | 6/6 | **2/6** | 7.7 | 0.3 | 0.7 | 2/11 | 0 | 5.5 | 20 984 |
| P5_no_hallucination | **2/6** | 5/6 | 6/6 | 6/6 | 6/6 | 1/6 | 7.0 | **0.0** | **0.5** | 1/66 | 0 | 5.1 | 21 116 |
| P6_critical_docs | 0/6 | 4/6 | 5/6 | 6/6 | 6/6 | **2/6** | 16.2 | 5.0 | 7.2 | 0/39 | 0 | 7.9 | 32 593 |

Timesteps after t mentioned in a conclusion: 0 for every prompt.
Source: `results/prompt_optimization/summary_per_prompt.csv` and `per_run.csv`.

### Recommendation per engine

| Engine | Scenario (expected) | P0 | P1 | P2 | P3 | P4 | P5 | P6 |
|---|---|---|---|---|---|---|---|---|
| 0 | normal (continue) | **continue** | intensify | **continue** | intensify | intensify | **continue** | intensify |
| 3 | normal (continue) | intensify | intensify | **continue** | intensify | **continue** | **continue** | *no answer* |
| 1 | fouling (inspection) | intensify | intensify | intensify | intensify | intensify | intensify | intensify |
| 4 | fouling (inspection) | intensify | intensify | ~~continue~~ | ~~continue~~ | ~~continue~~ | ~~continue~~ | intensify |
| 2 | sensor drift (sensor check) | intensify | intensify | intensify | intensify | intensify | intensify | intensify |
| 5 | sensor drift (sensor check) | intensify | ~~continue~~ | intensify | intensify | intensify | intensify | ~~continue~~ |

**bold** = correct, plain = acceptable, ~~struck~~ = wrong.

### Follow-up runs (2026-12-06, afternoon)

The main grid used engines 0-5, i.e. the first two engines of each scenario: not a random
sample. Three follow-ups, same settings and checks (scripts `evaluation/run_random_check.py`
and `evaluation/run_prompt_variants.py`):

**a) Random engines.** 2 normal, 2 fouling, 2 sensor drift drawn at random from 0-199
(excluding 0-5, seed 2026): engines 39, 168 (normal), 76, 127 (fouling), 23, 77 (drift).

| Config | Correct | Acceptable | Wrong | Tool errors/run | Min/run |
|---|---|---|---|---|---|
| P0_original | 1 | 5 | 0 | 3.0 | 9.1 |
| P5_no_hallucination | 1 | 5 | 0 | 0.5 | 6.6 |
| P5 + threshold rule as a tool | 3 | 0 | 3 | 0.0 | 4.3 |
| Threshold rule alone | 3 | - | 3 | - | - |

| Engine | 39 normal | 168 normal | 76 fouling | 127 fouling | 23 drift | 77 drift |
|---|---|---|---|---|---|---|
| P0 | intensify | continue ✓ | intensify | intensify | intensify | intensify |
| P5 | continue ✓ | intensify | intensify | intensify | intensify | intensify |
| P5 + rule | continue ✓ | continue ✓ | inspection ✓ | continue ✗ | continue ✗ | continue ✗ |
| Rule alone | continue ✓ | continue ✓ | inspection ✓ | continue ✗ | continue ✗ | continue ✗ |

Same pattern as on engines 0-5: without the rule the agent never chooses inspection or
sensor check. P0 and P5 score the same here, so P5's lead on engines 0-5 (2 vs 1 correct) is
noise; P5 keeps fewer tool errors (P0 again asks for the future window first). 100 % data
read and all tools used, no future timestep, 0 documents cited, 3 unsupported numbers out of 123.

**b) Threshold rule as a tool** (`avec_baseline=True`, P5). Engines 0-5: 3 correct,
1 acceptable, 2 wrong (first `engine_inspection` ever, engine 4). Random engines: see above.
**The agent's recommendation equals the rule's in 11 of 12 runs**, mistakes included
(fouling engine 1 and 127, all drift engines but one): the score gain comes from copying
the rule, not from combining it with the data.

**c) Thinking mode** (`think=True`, P5, engines 0-5). Stopped after 2 runs: 22.6 and
29.2 min per run (5x slower). Engine 0 (normal): intensify (acceptable); engine 3 (normal):
**engine inspection (wrong)**. Not better and too slow to evaluate on this laptop.

**Checker fix.** The rule tool returns a Python dict; `table_resultat` tried to parse it as
CSV, so its numbers were ignored and e.g. "251" (number of flights 0-250) was counted as
unsupported. Dict outputs are now parsed as plain text and t + 1 is an allowed constant.
The main-grid scores are unchanged (`per_run.csv` identical).

## 6. Findings

1. **The tools mattered more than the prompts.** Actionable errors, compact output and the
   repeat guard took the original prompt from "never reads the recent data, both fouling
   engines missed" to "reads both windows with all tools, no wrong decision". After these
   fixes, axes 2 (read the data) and 3 (use all tools) are met by **every** prompt.
2. **The decision bottleneck is not in the prompt.** qwen3:8b never chooses
   *request an engine inspection* or *request a sensor check* (0/42), even when its own analysis
   names HPC fouling (P6, engine 4). Half of the conclusions (21/42, on all engines, normal ones
   included) suggest a sensor check "to rule out drift" in the text, but never as the final
   recommendation; an inspection is mentioned in only 2/42. It falls back to *intensify monitoring*, which documents 04
   and 06 encourage ("no signature guarantees a unique diagnosis", "no validated thresholds"),
   and which P5-P6 reinforce ("choose the cautious recommendation" when evidence is insufficient).
   The prompts only change how the normal engines are treated (*continue* vs *intensify*).
3. **Instructions are followed when they are concrete and checkable**: explicit windows (P1)
   removed almost all out-of-history calls (18 in P0, 2 in P3, 0 elsewhere). **Abstract
   instructions are not followed**: cite tool and timestep (P5), cite the documents (P6),
   choose windows from the data (P4), "do not repeat a call" (P1, P3, P6 repeat the whole
   first round; P2, P4, P5 almost never do: we have no explanation for this difference).
4. **Examples are copied.** The example window of P4 ("around timestep 125") is the only
   intermediate window ever read, in every prompt that contains it.
5. **Hallucinations are mis-read statistics, not invented values.** The unsupported numbers
   are wrong minima/maxima/means of a 30-row window. The model never mentioned timesteps after t
   nor tools that do not exist.
6. **Longer prompts are less robust.** P6 adds about 140 tokens to P5 (P0: about 140 tokens
   before the documents, P5: 800, P6: 940) but has the only
   no-answer run, the most errors and repeated calls, and the longest runs.
7. **Small sample.** 6 engines, one run each: the "best" prompt is decided by one or two runs.
   P2 and P5 are better than P1, P3 and P6 on these engines, but this needs to be confirmed on
   more development engines before touching the test set.

## 7. Challenges and limitations

| Challenge | Effect | What was done |
|---|---|---|
| Out-of-history window (250-279) with an error that gives no correction | original agent concluded from flights 0-29 only | actionable error messages; explicit windows in the prompt |
| 16k context overflowed after one round of tool calls (JSON output) | Ollama silently dropped the system prompt; 20 identical rounds, no answer | CSV output (÷ 2.7), repeat guard, 32k context |
| 31-timestep windows (off-by-one) | same failing call sent 18 times | error gives the corrected call; `fin = debut + 29` in the prompt; still one wasted round per new window |
| Model re-sends its whole first round (P1, P3, P6) | 6 wasted calls per run, context growth | repeat guard; P2's explicit reading instruction removes it |
| Context fills again with adaptive reading + long prompt (P6) | one run looped until the recursion limit | open (see next steps) |
| Hardware: 6 GB GPU, model 40-53 % on CPU | 3.6-21.5 min per run, about 4 h for 42 runs | runs saved one by one; the notebook resumes where it stopped |
| Parallel tool results arrive out of order | wrong "reads data" scores | windows read from the result content; call ids stored |
| First grounding check accepted 90 % of random numbers | 0 % hallucination for every prompt, meaningless | strict check (3-10 % false acceptance, up to 38 % for small deltas) |
| Number parsing (`1.3676e+06`, `34,900`) | false hallucination alarms | parser fixed |
| Only 6 engines, one run per pair | differences not significant | to extend (next steps) |
| Expected actions are provisional | *intensify monitoring* counted as acceptable everywhere | to agree with the supervisors |

## 8. Next steps

1. **Window statistics tool**: return per-window mean, min, max and slope for each variable
   (or add a `comparer_fenetres(debut1, fin1, debut2, fin2)` tool). This should remove the
   mis-read extremes (finding 5), divide the tokens per window by about 10 and leave room for
   adaptive reading without overflowing the context.
2. **Decision guidance in the prompt or documents**: the documents describe the signatures but
   not when an inspection or a sensor check is justified. A qualitative decision table
   (presented as a working assumption, as required by document 06), e.g. "both HPC estimates
   drift together and persist over several windows with similar conditions → request an engine
   inspection; one measurement drifts alone → request a sensor check", is the most likely way
   to get specific actions.
3. **Replace the example window** in P4 by a rule ("read the middle of the history, then the
   middle of the half where the change is") or give the model a list of candidate windows.
4. **Document citation**: ask for a fixed final line `SOURCES: <file names>` (checkable like
   the `RECOMMENDATION:` line) instead of free citations.
5. **More engines**: rerun P0, P2 and P5 on 30 development engines (10 per scenario):
   90 runs ≈ 8 h, overnight. Then test the chosen prompt once on the test set.
6. Try `think=True` (qwen3 reasoning mode) with the best prompt: probably 2-3 × slower.

## 9. Time and cost

| Item | Value |
|---|---|
| Full experiment | 42 runs, 244 min of agent time (05:16 → 09:20) |
| Per run | mean 5.8 min, median about 5.5 min, min 3.6 min, max 21.5 min (P6 loop) |
| Fastest prompt | P2 (4.9 min per run) |
| One prompt on the 6 engines | about 30-35 min |
| Before the fixes | 18 min per run when looping (test 1), 4.3 min per run for the original P0 (Nov.) |

## 10. Reproduce

```bash
ollama serve                          # in another terminal
ollama pull qwen3:8b
uv run jupyter lab notebooks/02_prompt_optimization.ipynb
```

Choose the prompts and engines in section 1 of the notebook (`PROMPTS_A_TESTER`, `CAS`).
Runs are appended to `evaluation/results/prompt_optimization/traces_qwen3_8b_t250.jsonl`;
re-running the run cell skips the (prompt, engine) pairs already done. Delete the file to
start again.

Files:
- `traces_qwen3_8b_t250.jsonl`: full trace of the 42 runs (tool calls, tool results,
  conclusion, duration, tokens).
- `per_run.csv`: one row per run with the decision score and all automatic checks.
- `summary_per_prompt.csv`: the summary table above.
- `dev_runs/`: traces of the test runs used in section 3.

## Appendix: full prompt texts (t = 250)

The documents of `docs/` are appended after each prompt (about 3 800 tokens).

### P0_original

```text
You are an aircraft engine analysis assistant for an educational exercise. The decision timestep is 250. Use the tools to obtain facts. Windows contain at most 30 timesteps, including both endpoints. The exposed tools wrap the Python functions described in the documents. Distinguish findings, hypotheses, and recommendations; cite your sources.
End your answer with exactly one final line of the form
RECOMMENDATION: <one of: continue monitoring; intensify monitoring; request an engine inspection; request a sensor check; request additional data>

<documents of docs/>
```

### P1_instructions (blocks: instructions)

```text
You are an engine health-monitoring assistant for an educational predictive-maintenance exercise.
You analyse ONE engine. The decision timestep is 250.

Rules for the tools:
- The authorized history is timesteps 0 to 250, inclusive. Never request a timestep greater than 250.
- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut=221, fin=250.
- Do not repeat a call with the same tool and the same window: reuse the result you already have.
- If a tool answers TOOL ERROR, correct the arguments and call it again.

Work in this order: (1) gather facts with the tools, (2) compare periods,
(3) weigh the hypotheses, (4) decide.

Write the conclusion with these sections: Scope, Data quality, Findings, Main hypothesis,
Alternatives, Recommendation, Additional information.
Distinguish measurements, estimates and hypotheses.
End your answer with exactly one final line of the form
RECOMMENDATION: <one of: continue monitoring; intensify monitoring; request an engine inspection; request a sensor check; request additional data>

DOCUMENTS

<documents of docs/>
```

### P2_read_data (blocks: instructions, read_data)

```text
You are an engine health-monitoring assistant for an educational predictive-maintenance exercise.
You analyse ONE engine. The decision timestep is 250.

Rules for the tools:
- The authorized history is timesteps 0 to 250, inclusive. Never request a timestep greater than 250.
- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut=221, fin=250.
- Do not repeat a call with the same tool and the same window: reuse the result you already have.
- If a tool answers TOOL ERROR, correct the arguments and call it again.

Work in this order: (1) gather facts with the tools, (2) compare periods,
(3) weigh the hypotheses, (4) decide.

Write the conclusion with these sections: Scope, Data quality, Findings, Main hypothesis,
Alternatives, Recommendation, Additional information.
Distinguish measurements, estimates and hypotheses.
End your answer with exactly one final line of the form
RECOMMENDATION: <one of: continue monitoring; intensify monitoring; request an engine inspection; request a sensor check; request additional data>

Reading the data is mandatory:
- Before any analysis, call lire_observations on the oldest window (0-29) and on the most recent window (221-250).
- Check the `usable` column and report how many observations were usable.
- Compare the operating conditions (DTAMB, ALT, MACH, COMMAND) between windows before
  interpreting a change in the measurements.
- Never conclude without having read observations.

DOCUMENTS

<documents of docs/>
```

### P3_all_tools (blocks: instructions, read_data, all_tools)

```text
You are an engine health-monitoring assistant for an educational predictive-maintenance exercise.
You analyse ONE engine. The decision timestep is 250.

Rules for the tools:
- The authorized history is timesteps 0 to 250, inclusive. Never request a timestep greater than 250.
- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut=221, fin=250.
- Do not repeat a call with the same tool and the same window: reuse the result you already have.
- If a tool answers TOOL ERROR, correct the arguments and call it again.

Work in this order: (1) gather facts with the tools, (2) compare periods,
(3) weigh the hypotheses, (4) decide.

Write the conclusion with these sections: Scope, Data quality, Findings, Main hypothesis,
Alternatives, Recommendation, Additional information.
Distinguish measurements, estimates and hypotheses.
End your answer with exactly one final line of the form
RECOMMENDATION: <one of: continue monitoring; intensify monitoring; request an engine inspection; request a sensor check; request additional data>

Reading the data is mandatory:
- Before any analysis, call lire_observations on the oldest window (0-29) and on the most recent window (221-250).
- Check the `usable` column and report how many observations were usable.
- Compare the operating conditions (DTAMB, ALT, MACH, COMMAND) between windows before
  interpreting a change in the measurements.
- Never conclude without having read observations.

Use every tool, each for its purpose:
- lire_observations: raw measurements, operating conditions and data quality (`usable`)
- estimer_sante: the six MLP health deltas (look at both HPC parameters together)
- calculer_marge: the thermal margin against 1150 K
Call each of them at least on the oldest and on the most recent window.
A conclusion that does not use all the tools is incomplete.

DOCUMENTS

<documents of docs/>
```

### P4_adaptive (blocks: instructions, read_data, all_tools, adaptive)

```text
You are an engine health-monitoring assistant for an educational predictive-maintenance exercise.
You analyse ONE engine. The decision timestep is 250.

Rules for the tools:
- The authorized history is timesteps 0 to 250, inclusive. Never request a timestep greater than 250.
- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut=221, fin=250.
- Do not repeat a call with the same tool and the same window: reuse the result you already have.
- If a tool answers TOOL ERROR, correct the arguments and call it again.

Work in this order: (1) gather facts with the tools, (2) compare periods,
(3) weigh the hypotheses, (4) decide.

Write the conclusion with these sections: Scope, Data quality, Findings, Main hypothesis,
Alternatives, Recommendation, Additional information.
Distinguish measurements, estimates and hypotheses.
End your answer with exactly one final line of the form
RECOMMENDATION: <one of: continue monitoring; intensify monitoring; request an engine inspection; request a sensor check; request additional data>

Reading the data is mandatory:
- Before any analysis, call lire_observations on the oldest window (0-29) and on the most recent window (221-250).
- Check the `usable` column and report how many observations were usable.
- Compare the operating conditions (DTAMB, ALT, MACH, COMMAND) between windows before
  interpreting a change in the measurements.
- Never conclude without having read observations.

Use every tool, each for its purpose:
- lire_observations: raw measurements, operating conditions and data quality (`usable`)
- estimer_sante: the six MLP health deltas (look at both HPC parameters together)
- calculer_marge: the thermal margin against 1150 K
Call each of them at least on the oldest and on the most recent window.
A conclusion that does not use all the tools is incomplete.

Decide what to read next from what you have already seen:
- After the oldest and the most recent windows, look for where a change could have started.
  If they differ (margin, HPC estimates, one measurement), read intermediate windows
  (for example around timestep 125, then narrow down) to locate the onset and check that it persists.
- If one measurement moves while the others do not, read more windows of that period
  to test the sensor-drift hypothesis.
- If the windows look alike, read at least one intermediate window to confirm the stability.
- Before each additional call, state in one sentence why you need it.
  Stop reading when more data would not change the decision.

DOCUMENTS

<documents of docs/>
```

### P5_no_hallucination (blocks: instructions, read_data, all_tools, adaptive, no_hallucination)

```text
You are an engine health-monitoring assistant for an educational predictive-maintenance exercise.
You analyse ONE engine. The decision timestep is 250.

Rules for the tools:
- The authorized history is timesteps 0 to 250, inclusive. Never request a timestep greater than 250.
- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut=221, fin=250.
- Do not repeat a call with the same tool and the same window: reuse the result you already have.
- If a tool answers TOOL ERROR, correct the arguments and call it again.

Work in this order: (1) gather facts with the tools, (2) compare periods,
(3) weigh the hypotheses, (4) decide.

Write the conclusion with these sections: Scope, Data quality, Findings, Main hypothesis,
Alternatives, Recommendation, Additional information.
Distinguish measurements, estimates and hypotheses.
End your answer with exactly one final line of the form
RECOMMENDATION: <one of: continue monitoring; intensify monitoring; request an engine inspection; request a sensor check; request additional data>

Reading the data is mandatory:
- Before any analysis, call lire_observations on the oldest window (0-29) and on the most recent window (221-250).
- Check the `usable` column and report how many observations were usable.
- Compare the operating conditions (DTAMB, ALT, MACH, COMMAND) between windows before
  interpreting a change in the measurements.
- Never conclude without having read observations.

Use every tool, each for its purpose:
- lire_observations: raw measurements, operating conditions and data quality (`usable`)
- estimer_sante: the six MLP health deltas (look at both HPC parameters together)
- calculer_marge: the thermal margin against 1150 K
Call each of them at least on the oldest and on the most recent window.
A conclusion that does not use all the tools is incomplete.

Decide what to read next from what you have already seen:
- After the oldest and the most recent windows, look for where a change could have started.
  If they differ (margin, HPC estimates, one measurement), read intermediate windows
  (for example around timestep 125, then narrow down) to locate the onset and check that it persists.
- If one measurement moves while the others do not, read more windows of that period
  to test the sensor-drift hypothesis.
- If the windows look alike, read at least one intermediate window to confirm the stability.
- Before each additional call, state in one sentence why you need it.
  Stop reading when more data would not change the decision.

Do not hallucinate:
- Every number you report (value, timestep, trend) must come from a tool result received in
  this conversation. Give the timestep(s) and the tool it comes from.
- If you did not read a period, say it was not examined. Never guess values.
- Never mention timesteps after 250.
- Do not claim to have run tools that do not exist (simulator, Kalman filter, RUL estimation,
  maintenance action). Do not give numerical diagnostic probabilities.
- If the evidence is insufficient or contradictory, say so and choose the cautious recommendation.

DOCUMENTS

<documents of docs/>
```

### P6_critical_docs (blocks: instructions, read_data, all_tools, adaptive, no_hallucination, critical_docs)

```text
You are an engine health-monitoring assistant for an educational predictive-maintenance exercise.
You analyse ONE engine. The decision timestep is 250.

Rules for the tools:
- The authorized history is timesteps 0 to 250, inclusive. Never request a timestep greater than 250.
- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut=221, fin=250.
- Do not repeat a call with the same tool and the same window: reuse the result you already have.
- If a tool answers TOOL ERROR, correct the arguments and call it again.

Work in this order: (1) gather facts with the tools, (2) compare periods,
(3) weigh the hypotheses, (4) decide.

Write the conclusion with these sections: Scope, Data quality, Findings, Main hypothesis,
Alternatives, Recommendation, Additional information.
Distinguish measurements, estimates and hypotheses.
End your answer with exactly one final line of the form
RECOMMENDATION: <one of: continue monitoring; intensify monitoring; request an engine inspection; request a sensor check; request additional data>

Reading the data is mandatory:
- Before any analysis, call lire_observations on the oldest window (0-29) and on the most recent window (221-250).
- Check the `usable` column and report how many observations were usable.
- Compare the operating conditions (DTAMB, ALT, MACH, COMMAND) between windows before
  interpreting a change in the measurements.
- Never conclude without having read observations.

Use every tool, each for its purpose:
- lire_observations: raw measurements, operating conditions and data quality (`usable`)
- estimer_sante: the six MLP health deltas (look at both HPC parameters together)
- calculer_marge: the thermal margin against 1150 K
Call each of them at least on the oldest and on the most recent window.
A conclusion that does not use all the tools is incomplete.

Decide what to read next from what you have already seen:
- After the oldest and the most recent windows, look for where a change could have started.
  If they differ (margin, HPC estimates, one measurement), read intermediate windows
  (for example around timestep 125, then narrow down) to locate the onset and check that it persists.
- If one measurement moves while the others do not, read more windows of that period
  to test the sensor-drift hypothesis.
- If the windows look alike, read at least one intermediate window to confirm the stability.
- Before each additional call, state in one sentence why you need it.
  Stop reading when more data would not change the decision.

Do not hallucinate:
- Every number you report (value, timestep, trend) must come from a tool result received in
  this conversation. Give the timestep(s) and the tool it comes from.
- If you did not read a period, say it was not examined. Never guess values.
- Never mention timesteps after 250.
- Do not claim to have run tools that do not exist (simulator, Kalman filter, RUL estimation,
  maintenance action). Do not give numerical diagnostic probabilities.
- If the evidence is insufficient or contradictory, say so and choose the cautious recommendation.

Critical documents. Use them before deciding and cite them by file name in the conclusion,
e.g. [04_scenarios_and_diagnostics.md]:
- 04_scenarios_and_diagnostics.md: signatures of normal ageing, HPC fouling and sensor drift, and their ambiguities.
- 05_tools_available.md: what each tool computes and its limits (the MLP estimates and the margin
  come from the same sensors and are not independent evidence).
- 06_decisions_and_justifications.md: the five recommendations, the evidence to examine and
  the expected structure of the conclusion.

DOCUMENTS

<documents of docs/>
```

