"""Experiment 8, rerun: real Who&When traces, one trace per call, question and answer never redacted.

Answers the round-4 review of section 5.8: in the original typed and numbered views the entity detector also ran
over the task question and the correct answer (48 of 60 questions and 11 of 60 answers changed), so the comparison
mixed trace redaction with redaction of the answer key. Here the steps are taken from the original typed / numbered
inputs, but the question and ground truth always come from the full view. The full view is judged twice (full,
full_r2) to measure run-to-run variation. Brief: SPEC_real_neutral.md (no description of what each view keeps).

    python run_real.py run --model anthropic:claude-opus-5-5
    python run_real.py run --model openai:gpt-6.1-sol
    python run_real.py score
"""
import argparse
import csv
import json
import math
import pathlib
import random
import sys
import threading
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
JUDGE = HERE.parent
sys.path.insert(0, str(JUDGE.parent.parent))
import llm_client  # noqa: E402,F401
from llm_client import complete, cost_usd, traceable  # noqa: E402

VIEWS = ["full", "full_r2", "typed", "numbered"]
SRC = {"full": "full", "full_r2": "full", "typed": "typed", "numbered": "numbered"}
NAME = {"full": "Full, run 1", "full_r2": "Full, run 2", "typed": "Typed placeholder", "numbered": "Numbered placeholder"}
SPEC = (HERE / "SPEC_real_neutral.md").read_text()
LAB = json.loads((JUDGE / "labels.json").read_text())["real"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reasoning", "agent", "step"],
          "properties": {"reasoning": {"type": "string"}, "agent": {"type": "string"}, "step": {"type": "integer"}}}


def key(rid):
    return LAB[rid]["file"] + "|" + LAB[rid]["subset"]


def items():
    src = {}
    for v in ("full", "typed", "numbered"):
        for f in sorted((JUDGE / "runs" / "real" / v).glob("batch*/input.json")):
            for t in json.loads(f.read_text())["traces"]:
                src[(v, key(t["id"]))] = t
    out = []
    for v in VIEWS:
        for (sv, k), t in src.items():
            if sv != SRC[v]:
                continue
            full = src[("full", k)]
            out.append((v, k, dict(t, question=full["question"], ground_truth=full["ground_truth"])))
    random.Random(20261110).shuffle(out)
    return out


def tag_of(model):
    return model.replace(":", "_").replace("/", "_")


@traceable(run_type="chain", name="judge_real_trace")
def judge_one(provider, model, effort, view, k, t):
    user = (f"Question: {t['question']}\nCorrect answer: {t['ground_truth']}\nAgents: {', '.join(t['agents'])}\n\n"
            "Steps:\n" + "\n".join(t["steps"]))
    text, meta = complete(provider, model, SPEC, user, effort=effort, max_tokens=16000, schema=SCHEMA, cache_system=True)
    a = json.loads(text) if text else {}
    meta["cost_usd"] = cost_usd(meta)
    meta["reasoning"] = a.get("reasoning", "")
    return {"view": view, "key": k, "answer": {"agent": a.get("agent"), "step": a.get("step")}, "meta": meta}


def run(model_spec, effort, workers):
    provider, model = model_spec.split(":", 1)
    out = HERE / "answers_real" / f"{tag_of(model_spec)}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["view"], r["key"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    todo = [x for x in items() if (x[0], x[1]) not in done]
    print(f"{model_spec}: {len(done)} done, {len(todo)} to run")
    lock, cost = threading.Lock(), [0.0]
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def one(x):
        v, k, t = x
        try:
            r = judge_one(provider, model, effort, v, k, t, langsmith_extra={
                "tags": ["neutral-5.8", tag_of(model_spec), v], "metadata": {"view": v, "experiment": "neutral-5.8"}})
        except Exception as e:
            print("  ERR", v, k, type(e).__name__, str(e)[:150])
            return
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            cost[0] += r["meta"]["cost_usd"] or 0

    with Pool(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 40 == 0:
                print(f"  {i}/{len(todo)}  ${cost[0]:.2f}", flush=True)
    print(f"done: ${cost[0]:.2f} this run")


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def score():
    lines, rows = [], []
    lab_by_key = {}
    for rid, l in LAB.items():
        lab_by_key[key(rid)] = l
    for f in sorted((HERE / "answers_real").glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        R = defaultdict(dict)
        for r in recs:
            l = lab_by_key[r["key"]]
            try:
                st = int(r["answer"]["step"])
            except (TypeError, ValueError):
                st = None
            R[r["view"]][r["key"]] = dict(agent=int(str(r["answer"]["agent"]) == l["agent"]), step=int(st == int(l["step"])),
                                          near=int(st is not None and abs(st - int(l["step"])) <= 1))
        cost = sum(r["meta"].get("cost_usd") or 0 for r in recs)
        lines.append(f"\n=== {f.stem}: {len(recs)} answers, ${cost:.2f}")
        lines.append(f"{'view':22s}  n  agent (95% CI)        step (95% CI)         step within 1")
        for v in VIEWS:
            X = R[v]
            if not X:
                continue
            n = len(X); ka = sum(x["agent"] for x in X.values()); ks = sum(x["step"] for x in X.values())
            kn = sum(x["near"] for x in X.values())
            la, ha = wilson(ka, n); ls, hs = wilson(ks, n)
            lines.append(f"{NAME[v]:22s} {n:2d}  {100*ka/n:5.1f} ({100*la:4.1f}-{100*ha:4.1f})   {100*ks/n:5.1f} ({100*ls:4.1f}-{100*hs:4.1f})   {100*kn/n:5.1f}")
            rows.append(dict(model=f.stem, view=NAME[v], n=n, agent_acc=round(100 * ka / n, 1), step_acc=round(100 * ks / n, 1),
                             step_within_1=round(100 * kn / n, 1)))
        lines.append("Paired against Full, run 1 (discordant traces: only full / only other):")
        for v in ("full_r2", "typed", "numbered"):
            ks = sorted(set(R["full"]) & set(R[v]))
            for m in ("agent", "step"):
                b = sum(1 for k in ks if R["full"][k][m] and not R[v][k][m]); c = sum(1 for k in ks if R[v][k][m] and not R["full"][k][m])
                lines.append(f"  {NAME[v]:22s} {m:5s} {100*(c-b)/len(ks):+5.1f} pts  {b:2d}/{c:<2d}  McNemar p={mcnemar(b, c):.2g}")
    if rows:
        (HERE / "results").mkdir(exist_ok=True)
        with open(HERE / "results" / "real_neutral_summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (HERE / "report_real.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--effort", default="high")
    r.add_argument("--workers", type=int, default=6)
    sub.add_parser("score")
    a = ap.parse_args()
    run(a.model, a.effort, a.workers) if a.cmd == "run" else score()


if __name__ == "__main__":
    main()
