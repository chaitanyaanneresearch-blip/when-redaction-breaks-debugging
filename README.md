# When Redaction Breaks Debugging

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25220521.svg)](https://doi.org/10.5281/zenodo.25220521)

Code and data for the paper by Chaitanya Anne, Deepthi Sai Anantaneni and Satya Chalavadi, **"When Redaction Breaks Debugging: Measuring and Mitigating Diagnostic Information Loss in LLM Agent Traces"**. The paper is at [`paper/final/when_redaction_breaks_debugging_v4.pdf`](paper/final/when_redaction_breaks_debugging_v4.pdf) and its source is in `paper/arxiv/`.

The study compares ten redaction views of LLM-agent traces (full, typed placeholders, numbered placeholders, derived tokens, keyed pseudonyms and others). Each view is scored on how well a debugger can still diagnose faults and on how much personal data it leaks. The testbed is synthetic: the customers, emails, phones and ids are all generated, so no real personal data is included.

## Where each part of the paper lives

| Paper | Files |
|---|---|
| §4 Testbed, §5.1 probe results, Appendices A and D | `sim.py`, `tail_cells.py`, `build_nb.py`, `run_nb.py`; executed notebook, tables and figures in `notebook/`; text output `nb_out.txt` |
| §5.2 LLM judges, Appendix B | `llm_judge/` (briefs, every judge input and answer, labels, scorers; its own README) |
| §5.3 Presidio | `presidio_eval.py`, `presidio_*.txt`/`.log`, `results/presidio_*` |
| §5.4 Real agents' identity mistakes | `real_agent/` (`identity_v4.py`, protocol `prereg_identity_v4.md` with its hash, deviation log `deviations_v4.md`, v5 follow-ups, recall sweep `recall_sweep_v6.py`); `baseline_matched_v5.py` |
| §5.5 Content-free views and false accusations | `real_agent/judge_rule_brief.py`, `SPEC_neutral_retry_rule.md`, `results_rule_brief.csv` |
| §5.6 Who&When sanity check | `Agents_Failure_Attribution/` (third-party dataset, MIT licence, kept with its LICENSE) |
| Appendix E Linkage attacks | `linkage_v2.py`, `linkage_v3.py`, `results/linkage_*` |
| Appendix F Adjudication of contested labels | `human_labels/` (`llm_adjudication/`, `author_blind/`) |

Files named `*_DO_NOT_OPEN.json` are answer keys for the blind labelling sheets; open them only after labelling.

## Setup

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate   # Python 3.11+ should work
uv pip install -r requirements.txt anthropic openai langsmith
```

## Re-running

- Probe experiments: `python build_nb.py && python run_nb.py`, which writes `build/` and `nb_out.txt`. Section 5 of the notebook is the slow part (about 30 minutes on 2 cores, about 3 GB of memory). With seed 7 and the same scikit-learn version the tables should match `notebook/` exactly.
- Re-scoring saved LLM answers needs no API calls, for example `cd llm_judge && python score.py runs labels.json results`, plus the `*_report.py` scripts in `real_agent/`.
- Running models again needs API keys. `llm_client.py` reads them from a `properties.json` next to it (or the path in `PROPERTIES_JSON`), with entries such as `{"anthropic": {"api_key": "..."}, "openai": {"api_key": "..."}}`. LangSmith tracing and an optional LLM gateway are off unless configured. Every call stores its raw reply, token usage and request id. No refusal fallback is enabled, so the evaluated model is never swapped silently.

Models used: `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`, `gpt-6-luna`, `gpt-6.1-sol`, `gpt-6.1-terra`. The providers returned no dated snapshot ids, so later runs may differ.

## Licence

Code: MIT (`LICENSE`). Paper, data, results and figures: CC BY 4.0 (`LICENSE-DATA.md`). The Who&When dataset in `Agents_Failure_Attribution/` keeps its own MIT licence.

## Citation

Archived on Zenodo: [10.5281/zenodo.25220521](https://doi.org/10.5281/zenodo.25220521) (version 1.0). Please cite the paper and this archive.
