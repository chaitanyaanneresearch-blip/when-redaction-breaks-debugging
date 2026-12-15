"""Run the LLM-judge batches through the Claude or OpenAI API instead of pasting prompts into sessions.

Reads the same inputs the original run used (runs/<kind>/<view>/batch*/input.json) and the same briefs
(SPEC_synthetic.md, SPEC_real.md), and writes answers in the layout score.py expects:

    runs_api/<tag>/<kind>/<view>/batch<k>/output.json      the JSON array of answers
    runs_api/<tag>/<kind>/<view>/batch<k>/response.json    raw text, model, usage, request id

Usage (from this folder, with the project venv):
    python run_judge.py --provider anthropic --model claude-sonnet-5-5 --tag sonnet55_r2
    python run_judge.py --provider openai --model <model> --tag openai_r1
    python run_judge.py ... --kinds syn --views full placeholder --dry-run
    python score.py runs_api/<tag> labels.json results_api/<tag>

Batches that already have an output.json are skipped, so an interrupted run can simply be restarted.
Every call is traced to LangSmith (project from properties.json) with the tag, kind, view and batch as metadata.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # research-folder root: llm_client.py
from llm_client import complete, default_model, traceable  # noqa: E402
from metrics import score  # noqa: E402

SPEC = {"syn": HERE / "SPEC_synthetic.md", "real": HERE / "SPEC_real.md"}

# The original sessions were told to read two files and write one. Over the API the brief becomes the system
# prompt and the input file is sent inline; the rest of the instruction is kept word for word where it applies.
USER_TMPL = (
    "You are an LLM debugger taking part in an evaluation. The instructions are in the system prompt and the "
    "input file is below. Do the task for every trace in the input. Judge each trace by reading it yourself. "
    "Answer every trace.\n\nReply with the JSON array described under Output and nothing else.\n\n"
    "<input.json>\n{input}\n</input.json>"
)


def parse_array(text):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("no JSON array in reply")
    return json.loads(text[start:end + 1])


LABELS_PATH = HERE / "labels.json"
_LABELS = None


def labels_for(kind, ids):
    global _LABELS
    if _LABELS is None:
        _LABELS = json.loads(LABELS_PATH.read_text())
    L = _LABELS["synthetic" if kind == "syn" else "real"]
    return {i: L[i] for i in ids if i in L}


@traceable(run_type="chain", name="judge_batch")
def judge(provider, model, effort, kind, inp, retries=1):
    """Judge one input batch. Returns {"answers": [...], "calls": [...]}; the answers are in input order."""
    ids = [t["id"] for t in inp["traces"]]
    system = SPEC[kind].read_text()
    answers, calls = {}, []
    todo = inp
    for attempt in range(retries + 1):
        user = USER_TMPL.format(input=json.dumps(todo, ensure_ascii=False, indent=1))
        t0 = time.time()
        text, meta = complete(provider, model, system, user, effort=effort)
        meta.update(attempt=attempt, seconds=round(time.time() - t0, 1), text=text)
        try:
            for a in parse_array(text):
                if isinstance(a, dict) and a.get("id") in ids:
                    answers[a["id"]] = a
        except Exception as e:  # malformed reply: retry the whole remainder
            meta["parse_error"] = str(e)
        calls.append(meta)
        missing = [i for i in ids if i not in answers]
        if not missing:
            break
        todo = dict(inp, traces=[t for t in inp["traces"] if t["id"] in missing])
    return {"answers": [answers[i] for i in ids if i in answers], "calls": calls}


_PROJECT_ID = None


def _project_id(c):
    """Id of the tracing project, created if this is its first run (feedback must name its project)."""
    global _PROJECT_ID
    if _PROJECT_ID is None:
        name = os.environ.get("LANGSMITH_PROJECT", "default")
        for attempt in range(6):  # the trace upload may be creating the project at the same moment
            try:
                _PROJECT_ID = c.read_project(project_name=name).id
                break
            except Exception:
                try:
                    _PROJECT_ID = c.create_project(name).id
                    break
                except Exception:
                    time.sleep(2)
    return _PROJECT_ID


def monitor_feedback(run_id, kind, res, ids):
    """Attach accuracy and health metrics to the traced judge_batch run, so the LangSmith project's monitoring
    charts show quality next to latency, tokens and cost. Silent no-op when tracing is off."""
    if not (run_id and os.environ.get("LANGSMITH_API_KEY")):
        return
    from langsmith import Client
    c = Client()
    m = score(kind, res["answers"], labels_for(kind, ids))
    m.update(parse_errors=sum("parse_error" in x for x in res["calls"]), retries=len(res["calls"]) - 1,
             refusals=sum(x.get("stop_reason") == "refusal" for x in res["calls"]))
    session_id = _project_id(c)
    for k, v in m.items():
        if v is not None:
            c.create_feedback(run_id=run_id, key=k, score=v, session_id=session_id)
    c.flush()


def run_batch(provider, model, effort, kind, inp_path, out_dir, tag, retries):
    inp = json.loads(inp_path.read_text())
    ids = [t["id"] for t in inp["traces"]]
    view, batch = inp_path.parent.parent.name, inp_path.parent.name
    run_id = uuid.uuid4()
    res = judge(provider, model, effort, kind, inp, retries,
                langsmith_extra={"run_id": run_id, "tags": [tag, kind, view],
                                 "metadata": dict(tag=tag, kind=kind, view=view, batch=batch, provider=provider, model=model)})
    write_outputs(out_dir, res)
    try:
        monitor_feedback(run_id, kind, res, ids)
    except Exception as e:
        print("  (feedback not sent:", e, ")")
    return out_dir, len(res["answers"]), len(ids)


def write_outputs(out_dir, res):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "response.json").write_text(json.dumps(res["calls"], indent=1, ensure_ascii=False))
    (out_dir / "output.json").write_text(json.dumps(res["answers"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["anthropic", "openai"], required=True)
    ap.add_argument("--model", help="defaults to <provider>.model in properties.json")
    ap.add_argument("--effort", default="high", help="reasoning effort; pass '' for OpenAI models without reasoning")
    ap.add_argument("--tag", required=True, help="name of this run, e.g. sonnet55_r2")
    ap.add_argument("--kinds", nargs="+", default=["syn", "real"], choices=["syn", "real"])
    ap.add_argument("--views", nargs="+", help="limit to these views")
    ap.add_argument("--src", default="runs", help="folder holding the inputs (default: runs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=1, help="re-ask for traces missing from a reply")
    ap.add_argument("--dry-run", action="store_true", help="list the batches and exit")
    a = ap.parse_args()
    model = a.model or default_model(a.provider)
    if not model:
        ap.error(f"no --model and no {a.provider}.model in properties.json")

    jobs = []
    for kind in a.kinds:
        for inp in sorted((HERE / a.src / kind).glob("*/batch*/input.json")):
            view = inp.parent.parent.name
            if a.views and view not in a.views:
                continue
            out = HERE / "runs_api" / a.tag / kind / view / inp.parent.name
            if (out / "output.json").exists():
                continue
            jobs.append((kind, inp, out))
    print(f"{a.provider}/{model} effort={a.effort or 'none'} tag={a.tag}: {len(jobs)} batches to run")
    if a.dry_run:
        for kind, inp, out in jobs:
            print("  ", inp.relative_to(HERE), "->", out.relative_to(HERE))
        return
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_batch, a.provider, model, a.effort or None, k, i, o, a.tag, a.retries): o for k, i, o in jobs}
        for f in as_completed(futs):
            try:
                out, got, n = f.result()
                print(f"  {'ok ' if got == n else 'GAP'} {got}/{n}  {out.relative_to(HERE)}")
            except Exception as e:
                print(f"  ERR {futs[f].relative_to(HERE)}: {type(e).__name__}: {e}")
    (HERE / "runs_api" / a.tag / "run.json").write_text(json.dumps(dict(provider=a.provider, model=model, effort=a.effort), indent=1))


if __name__ == "__main__":
    main()
