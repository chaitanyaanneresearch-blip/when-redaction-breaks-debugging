"""Hash-sentence ablation for section 5.7 (review run 2, must-fix 2).

Same models, same one-trace-per-call protocol, same 90 field-hash trace-views and labels as run_neutral.py.
The only change to SPEC_neutral.md is one added sentence telling the judge that replaced values are hashes and
that equal values share a hash within a trace. Control arm = the existing neutral answers (answers/<model>.jsonl).

    python run_hash_ablation.py run --model anthropic:claude-opus-5-5
    python run_hash_ablation.py run --model openai:gpt-6.1-sol
    python run_hash_ablation.py score
Outputs: answers_hash_ablation/<model>.jsonl, results/hash_ablation.csv, report_hash_ablation.txt.
"""
import argparse
import csv
import json
import pathlib
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_neutral as N  # noqa: E402

BASE = "Some values in the trace may have been removed or replaced before you see it."
SENTENCE = (" Replaced values are hashes such as h_3fa2c1d0; within one trace, equal values have equal hashes, "
            "so you can compare two hashed values for equality.")
assert BASE in N.SPEC
SPEC_HASH = N.SPEC.replace(BASE, BASE + SENTENCE)
OUT = HERE / "answers_hash_ablation"


def run(model_spec, effort, workers):
    provider, model = model_spec.split(":", 1)
    N.SPEC = SPEC_HASH  # judge_one reads the module-level SPEC
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{N.tag_of(model_spec)}.jsonl"
    done = {json.loads(l)["answer"]["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [(v, t) for v, t in N.traces() if v == "field_hash" and t["id"] not in done]
    print(f"{model_spec}: {len(done)} done, {len(todo)} to run", flush=True)
    lock = threading.Lock()
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def one(vt):
        v, t = vt
        try:
            r = N.judge_one(provider, model, effort, v, t, langsmith_extra={
                "tags": ["hash-ablation-5.7", N.tag_of(model_spec), v],
                "metadata": {"view": v, "experiment": "hash-ablation-5.7"}})
        except Exception as e:
            print("  ERR", t["id"], type(e).__name__, str(e)[:150], flush=True)
            return
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")

    with Pool(max_workers=workers) as ex:
        list(ex.map(one, todo))
    recs = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    print(f"done: {len(recs)} answers, ${sum(r['meta'].get('cost_usd') or 0 for r in recs):.2f}", flush=True)


def score():
    lines, rows = [], []
    for f in sorted(OUT.glob("*.jsonl")):
        ctrl_f = HERE / "answers" / f.name
        arms = {"neutral (control)": ctrl_f, "neutral + hash sentence": f}
        res = {}
        for arm, path in arms.items():
            ans = {}
            for l in path.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    if r["meta"].get("stop_reason") == "refusal":
                        continue  # refusals parse as "no fault"; exclude them in both arms
                    if N.LABELS[r["answer"]["id"]]["view"] == "field_hash":
                        ans[r["answer"]["id"]] = r["answer"]
            rr = N.rows_syn(list(ans.values()), {i: N.LABELS[i] for i in ans})
            by_tid = {N.LABELS[i]["tid"]: x for i, x in zip(ans, rr)}
            res[arm] = by_tid
        lines.append(f"\n=== {f.stem}: field-hash view, 90 traces per arm")
        for arm, by_tid in res.items():
            F = [x for x in by_tid.values() if x["faulty"]]
            C = [x for x in by_tid.values() if not x["faulty"]]
            ito = [N.LABELS_BY_TID[t] for t in by_tid if N.LABELS_BY_TID[t]["fault"] == "ignored_tool_output"]
            ito_loc = sum(by_tid[t]["loc"] for t in by_tid if N.LABELS_BY_TID[t]["fault"] == "ignored_tool_output")
            loc = sum(x["loc"] for x in F)
            fa = sum(x["flagged"] for x in C)
            lines.append(f"  {arm:26s} localized {loc}/{len(F)} ({100*loc/len(F):.1f}%)  "
                         f"ignored_tool_output {ito_loc}/{len(ito)}  false alarms {fa}/{len(C)}")
            rows.append(dict(model=f.stem, arm=arm, localized=loc, n_faulty=len(F), ito_localized=ito_loc,
                             n_ito=len(ito), false_alarms=fa, n_correct=len(C)))
        a, b = res["neutral (control)"], res["neutral + hash sentence"]
        tids = [t for t in a if t in b and a[t]["faulty"]]
        x = sum(1 for t in tids if a[t]["loc"] and not b[t]["loc"]); y = sum(1 for t in tids if b[t]["loc"] and not a[t]["loc"])
        lines.append(f"  paired (all faults): only control {x}, only hash-sentence {y}, n={len(tids)}, McNemar p={N.mcnemar(x, y):.2g}")
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "hash_ablation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    txt = "\n".join(lines)
    (HERE / "report_hash_ablation.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--model")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    N.LABELS_BY_TID = {}
    for i, L in N.LABELS.items():
        if L["view"] == "field_hash":
            N.LABELS_BY_TID[L["tid"]] = L
    run(a.model, a.effort, a.workers) if a.cmd == "run" else score()
