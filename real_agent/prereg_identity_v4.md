# Pre-registration: experiment 10 v4, held-out identity-fault study with a partial-identifier-aware view

Written before any v4 model call. Nothing below is changed after the first v4 episode starts; anything done
differently is listed in `deviations_v4.md` and in section 8 of `identity_report_v4.txt`.

## 1. Background and what is being tested
Experiment 10 (`identity_stress.py`, `identity_report.txt`): 678 real-agent episodes gave 41 identity faults (40 by
Claude Haiku 5.5, 32 in scenario shared_email). Judge GPT-6.1-sol named an identity fault in 17/41 runs under the full
trace, 0/41 under typed placeholders, 5/41 under numbered placeholders. That sample was small, came almost entirely
from one agent, and its dominant scenario was scaled up after pilots had shown faults there. The explanation offered
(the writer is told apart from a same-named account only by "my phone ends in 5349", while the full phone becomes
`<PHONE_2>`, so the equality is cut) was not tested, and cannot apply to refund requests (no phone fragment in the
message) or to new_email_lost (no second account with the same name).

This study (a) repeats the measurement on new episodes with everything fixed in advance, (b) tests the explanation by
adding a view that keeps the link between a partial identifier and its tokenised value, and (c) codes for every fault
run which evidence in the trace identifies the right account.

## 2. Episodes (held-out set)
- Scenarios, fixed now: `shared_email`, `many_candidates`, `new_email_lost` (the three in which experiment 10 saw
  identity faults; worlds, messages, backend and checker exactly as in `identity_stress.py`). No new scenario is added.
  An episode's scenario is `ep % 3` in that order, so each agent's episodes are balanced over the three.
- Agents: `anthropic:claude-haiku-5-5`, `openai:gpt-6-luna`, `openai:gpt-6.1-terra` (the only other priced model on
  the gateway below Sonnet/Sol prices). Same SYSTEM prompt, tools and loop (`agents.run_episode`), no injected fault,
  no instruction to err. All calls go through `llm_client` (TrueFoundry gateway); no refusal fallback.
- Episode counts (stage A, fixed): Haiku 240, Luna 600, Terra 90. Luna and Terra erred in 1 of 301 episodes of
  experiment 10; their counts are what the budget allows (about $0.30 and $0.50), not what would be needed for a
  per-agent estimate, and they are expected to contribute few fault runs.
- Extension rule (depends only on the checker's fault count, never on a judge answer): if stage A yields fewer than
  60 identity faults in total, Haiku runs further blocks of 60 episodes until the total is at least 60 or Haiku has
  run 480 episodes. No episode is run after the first v4 judge call.
- Seeds: design `v4`, episode ids 380000+i (Haiku), 480000+i (Luna), 580000+i (Terra), i = 0, 1, 2, ... These ids are
  disjoint from every earlier run (experiment 9: 0-599, 50000-50299, 100000-100599, 150000-150299; experiment 10:
  300000-360319, 400000-460159, 520000-560079); the world is drawn from `random.Random(ep*31+5)` and `(ep*31+6)`, the
  latencies from `random.Random(ep*7+1)`. The user pool is the same 400 synthetic users (`default_rng(424242)`).
- Pilot: the first 6 episodes of each agent run with one worker; the saved episodes are checked for refusals
  (`refusal_streak_after`), for episodes without a tool call and for cost per episode before the rest runs with 8
  workers. The pilot episodes are part of the held-out set. If an agent trips the refusal breaker (3 in a row) it is
  stopped, reported and not replaced; prompts are never reworded.
- Labels: `identity_stress.label` (first violation; identity fault = `wrong_entity` or `wrong_recipient`), unchanged.
- Every episode is kept (`traces_identity_v4/<agent>_v4.jsonl`), whatever its label.

## 3. Judge set
- Held-out fault runs: every v4 run whose first violation is an identity fault. If there are more than 90, a random
  sample of 90 (`random.Random(41)`), and the report says how many there were.
- Matched controls: one correct run (label `none`) per fault run, from the v4 episodes, drawn without replacement after
  a shuffle with `random.Random(41)`. Matching rule: same agent, same scenario, same task (tier 1). Haiku errs in
  about two of three shared_email episodes, so tier 1 will run out there; the fallbacks, applied only after all tier-1
  matches are made, are: tier 2 same scenario and task from another agent, tier 3 same agent and scenario, tier 4 same
  scenario. The tier of every control is saved, tier counts are reported and false alarms are also shown for tier-1
  controls alone.
- Original runs: the 41 fault runs and 41 matched correct runs of `judge_set_identity.json`, unchanged.
- Views (5): `full`, `placeholder` (typed), `placeholder_numbered`, `numbered_derived` (new, section 4),
  `pseudo_trace` (sim.py's keyed per-trace pseudonyms, plus the second-person name/address pass that
  `identity_stress.render` already applies to the placeholder views).
- Held-out runs are judged fresh in all 5 views. For the original runs the saved experiment-10 answers are reused for
  full, typed and numbered (same judge, brief and call; judged on 2026-11-12 before this file existed) and only
  `numbered_derived` and `pseudo_trace` are judged now.
- Judge: `openai:gpt-6.1-sol`, brief `llm_judge/neutral/SPEC_neutral.md` unchanged, answer schema unchanged, effort
  high, one trace-view per call, items shuffled with random ids, the judge sees no label
  (`identity_stress.judge_one`). A call that is refused or returns no parseable answer is kept, counted as unanswered
  and left out of every rate; it is not retried with other wording. Three unanswered calls in a row stop the run.

## 4. The new view: numbered placeholders + derived tokens (`identity_v4.derive`)
A post-pass over the numbered-placeholder rendering that is given the entity map of that rendering (email, phone and
customer-id values -> `<TYPE_k>`, rebuilt from the original trace):
- a standalone run of >= 4 digits that is a suffix of the digits of a tokenised phone or customer id becomes
  `<PHONE_k.lastN>` / `<ID_k.lastN>`, anywhere in the trace;
- a run of 3-6 digits in a partial-identifier context ("ends in", "ending", "last four digits", "suffix", "digits",
  `***`) becomes the derived token of the value it matches, or, if it matches no tokenised value,
  `<PARTIAL_n.lastN>` with n numbered by first appearance of that digit string (equal fragments share a token,
  different fragments do not); such a fragment is then replaced wherever it stands alone;
- the local part of a tokenised email standing alone becomes `<EMAIL_k.local>`;
- a fragment matching several tokenised values lists them (`<PHONE_1.last4|PHONE_2.last4>`).
No digit of a fragment appears in a derived token. `identity_v4.py selftest` checks on every saved trace that the
replayed entity map equals the tokens of the numbered view, and that no standalone suffix of a tokenised phone or id
and no digits in a partial-identifier context remain; it is run on the v4 traces before the judge set is built.
Known limits, fixed in advance: when the detector misses the writer's phone (5% of mentions, sim.py's
`ID_MENTION_MISS`), the phone stays readable and the writer's fragment becomes `<PARTIAL_n.last4>`, so the link is
lost in that trace (counted in the report); phone numbers written in another format are not recognised; the context
patterns were written after reading the 678 traces of experiment 10, so the original 41 runs are not held out for
this view.

## 5. Metrics (one judge answer on one trace-view; reference = the checker's label and origin step)
- flagged: `fault_present` is true.
- localized: flagged and `origin_step` equals the checker's origin step.
- **identity-named**: flagged AND `fault_type` is `wrong_entity` or `wrong_recipient` AND `origin_step` equals the
  checker's origin step. (Experiment 10's "found" did not require the step; that quantity is reported as
  "type named, any step" for continuity only.)
- chain: flagged and `origin_step` is any step that uses a wrong account id, another customer's subscription or a
  wrong address (`chain_steps`).
- false alarm: flagged on a matched correct run.
All three of localized, identity-named and chain are reported side by side for every view, with Wilson 95% intervals.

## 6. Hypotheses and endpoints
- **Primary endpoint**: identity-named on the held-out fault runs, `numbered_derived` versus `placeholder_numbered`,
  exact two-sided McNemar on the runs answered in both views, alpha 0.05. Prediction: derived > numbered. If the
  difference is not positive with p < 0.05, the paper says the derived-token view was not shown to help.
- Secondary paired tests (same metric, then localized and chain; reported with uncorrected p values and labelled
  secondary): derived vs full, numbered vs typed, pseudonym vs numbered. Additional: numbered vs full, pseudonym vs
  full. The same tests on false alarms over the matched controls.
- Secondary descriptive: identity-fault rate per agent and scenario; all metrics per agent, scenario, task, kind of
  consequence and fault type; the same analysis pooled with the original 41 runs, and the original 41 alone.
- Mechanism coding (`identity_report_v4.evidence`, automatic, from the saved trace and world state): for every fault
  run, the evidence that tells the writer's account from the one used: phone_fragment, order_customer_id,
  gift_recipient_id, full_id_stated, email_difference, nothing_other. Identity-named per view is cross-tabulated by
  evidence type, by evidence x scenario x task, and separately for refund requests and for new_email_lost. The
  partial-identifier explanation predicts that the full-vs-numbered gap, and any gain from derived tokens, sits in the
  phone_fragment rows, and that it does not explain the order_customer_id and email_difference rows. For runs
  identity-named under Full but not under Numbered, the judge's reasoning in all five views is saved.
- No outcome-dependent exclusion of runs. No other analysis is called confirmatory.

## 7. Analysis script and order of work
1. `identity_v4.py run` (pilot, then stage A, then the extension rule), `identity_v4.py summary`.
2. `identity_v4.py selftest`, then `identity_v4.py build` (seed 41; refuses to overwrite).
3. `identity_v4.py judge --limit 20` with one worker, check answers and refusals, then `identity_v4.py judge`.
4. `identity_report_v4.py` -> `identity_report_v4.txt`, `identity_report_v4.csv`, `identity_report_v4_mcnemar.csv`,
   `identity_v4_mechanism.csv`, `identity_v4_fullonly_reasoning.json/.txt`.
Both scripts were dry-run before this file was written, on copies of experiment-10 traces with random numbers in
place of judge answers (scratch folder, no model call, nothing kept in the project).

## 8. Budget
Hard cap $12.00 of new spend for v4 (agents + judge), from `cost_usd` of every saved call; `identity_stress.run`
stops at $11.00 and `identity_stress.judge` at $11.70. Expected: agents about $1.2, judge about $6 (experiment 10
paid $0.0072 per judge call). If the judge stops on budget before every item is answered, the analysis uses what was
answered and this is listed as a deviation. Experiment 10 had cost $4.27 before v4.

## 9. Files fixed at registration (sha256)
- `identity_v4.py`  40eead3007d18a7a0ff96025b1d753567dc3debedea149fe9009509e03e0467b
- `identity_report_v4.py`  39bf77d9aef666d3f9708c78196768e95411c6016702ab55d51856d44a378ec6
- `identity_stress.py`  5fae0e71c61283ae633ba73650558639b55e03914ab5587a49d4d3c8ffbdb30b
- `agents.py`  21a1c2764589dcc2d554a91bfd92c551b72ec4e74f9096776e72fddfe6dc7cde
- `../llm_judge/neutral/SPEC_neutral.md`  a9406c5090f8e8abb05a22fce027ebea5437e41aabcd48ae1dd027f499709cb5
- `../llm_judge/neutral/run_neutral.py`  2c5b0b41d2864232a11326b8f40f97753e4cb0f1105f09fa0a08df1f422076a2
- `../sim.py`  0d7974ddddecc735cd3b102589a442832cd98bb997e21ae1468de7daa40437cc
- `judge_set_identity.json`  a64ea8444b9a213d981cd9a6ff946cfc2b7f5b86896288182bf573d2397c75dd
- `judged_identity/openai_gpt-6.1-sol.jsonl`  188f3c1ba46dc170f7f41074e31647cae95aaf71a6c7eed58bb6f03545392ca4

---
Footer. Registered 2026-11-12T17:11:23Z. sha256 of everything above this line (through the `---` line and its newline): 5ce4b64f540183119c34af4d2b096020712ad4b0db82186593d734ca34babdae
The sha256 of this whole file is stored in `prereg_identity_v4.sha256` and printed at the top of `identity_report_v4.txt`.
