# LLM-judge validation (sections 5.7 and 5.8 of the paper)

Run on 9 Nov 2026 with Claude Sonnet 5.5 (`claude-sonnet-5-5`), one session per batch.

## Files
- `build_inputs.py` builds the batches. It executes the first part of the notebook's code (`sim.py`, sections 1-2)
  to get the corpus and the redaction views, samples 20 correct traces and 10 per fault type (seed 20261109),
  and renders them under five views. For the real part it samples 60 Who&When traces (at most 25,000 characters,
  numeric step label), detects entities with spaCy `en_core_web_sm` plus regular expressions, and writes
  full / typed / numbered views. Paths resolve relative to this folder; set WHOWHEN_DIR if the dataset is cloned elsewhere.
- `SPEC_synthetic.md`, `SPEC_real.md`: the brief each judge session received, word for word.
- `runs/syn/<view>/batch<k>/input.json` and `output.json`: what the judge saw and what it answered (synthetic).
- `runs/real/<view>/batch<k>/…`: the same for Who&When. `runs/rerun/full/…`: second run of the unredacted view.
- `labels.json`: ground truth, keyed by the per-view random trace id. Never shown to a judge.
- `probe_same.py`: trains the notebook's probe on the 3,689 traces from other users and scores the same 90 traces.
- `score.py`: joins outputs with labels. `python3 score.py runs labels.json results` rewrites `results/`. `probe_same.py results/probe_same_traces.json` re-creates the probe comparison (about 10 minutes).
- `results_report.txt`: the printed report. `results/*.csv`: the tables behind the paper's numbers.

## Prompt given to each session
"You are an LLM debugger taking part in an evaluation. Read the instructions in <SPEC file> and the input in
<input.json>. Do the task for every trace in the input and write your answers as a JSON array to <output.json>.
Rules: read only those two files. Do not read, list or search any other file or directory, do not look for labels
or source code, and do not use the web. Judge each trace by reading it yourself; do not write rule-based code that
classifies traces. Answer every trace."

## Limits
One model, one run per view (two for the real full view), 90 synthetic and 60 real traces. The synthetic judge
was told the agent's procedures and the fault definitions. Who&When has no identity faults and no PII labels.
The Who&When traces themselves are redistributed here only inside the judge inputs; the dataset is at
https://github.com/mingyin1/Agents_Failure_Attribution.
