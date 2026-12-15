"""Extra judge runs for the review round of 2026-11-12 (must-fix 1, 2 and the coordinator's additions A, B).

Same call as every identity judgement so far: identity_stress.judge_one (neutral brief SPEC_neutral.md, one trace per
call, effort high, answer schema, raw answer kept, no refusal fallback). Nothing existing is overwritten: every job
appends to its own file under judged_identity_v5/ and is resumable.

Jobs
  repeat    openai:gpt-6.1-sol, the held-out items of judge_set_identity_v4.json in the numbered and numbered+derived
            views, a second time (run-to-run variance; same input text as the first run)
  luna      openai:gpt-6-luna, the held-out items of judge_set_identity_v4.json, all five views (second judge)
  rerender  openai:gpt-6.1-sol, judge_set_identity_v5_rerender.json (trace-views whose text changed when the
            many_candidates address inventory was fixed; built by identity_privacy_v5.py)
  presidio  openai:gpt-6.1-sol, judge_set_identity_v5_presidio.json (numbered+derived built from Presidio config B
            detections, held-out faults + controls; built by identity_presidio_v5.py)

    python judge_extra.py run --job luna --limit 10 --workers 1      # pilot
    python judge_extra.py run --job luna --workers 8
    python judge_extra.py cost
"""
import argparse
import json
import pathlib
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import identity_stress as IS  # noqa: E402
import llm_client  # noqa: E402

OUT = HERE / "judged_identity_v5"
CAP_USD = 9.0           # all jobs of this file together (coordinator's cap for this round)
JOBS = {"repeat": ("openai:gpt-6.1-sol", "v4", ("placeholder_numbered", "numbered_derived")),
        "luna": ("openai:gpt-6-luna", "v4", ("full", "placeholder", "placeholder_numbered", "numbered_derived", "pseudo_trace")),
        "rerender": ("openai:gpt-6.1-sol", "judge_set_identity_v5_rerender.json", None),
        "presidio": ("openai:gpt-6.1-sol", "judge_set_identity_v5_presidio.json", None)}


def items_of(job):
    model, src, views = JOBS[job]
    if src == "v4":
        S = json.loads((HERE / "judge_set_identity_v4.json").read_text())
        return [x for x in S["items"] if S["labels"][x["id"]]["cohort"] == "heldout" and x["view"] in views]
    return json.loads((HERE / src).read_text())["items"]


def out_of(job):
    return OUT / f"{job}__{JOBS[job][0].replace(':', '_')}.jsonl"


def read(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def spent():
    return sum(r["meta"].get("cost_usd") or 0 for f in sorted(OUT.glob("*.jsonl")) for r in read(f)) if OUT.exists() else 0.0


def run(job, limit, workers):
    model_spec = JOBS[job][0]
    provider, model = model_spec.split(":", 1)
    OUT.mkdir(exist_ok=True)
    out = out_of(job)
    done = {r["id"] for r in read(out)}
    todo = [x for x in items_of(job) if x["id"] not in done]
    if limit:
        todo = todo[:max(0, limit - len(done))]
    print(f"{job} {model_spec}: {len(done)} done, {len(todo)} to run; spent on all extra jobs ${spent():.2f} (cap ${CAP_USD})")
    lock, cost, stop, unans = threading.Lock(), [0.0], [False], [0]
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def one(item):
        if stop[0]:
            return
        try:
            r = IS.judge_one(provider, model, item, langsmith_extra={"tags": ["exp10-identity-judge-v5", job, item["view"]]})
        except llm_client.RefusalBreaker as e:
            stop[0] = True
            print("  STOP:", e)
            return
        except Exception as e:
            print("  ERR", item["id"], type(e).__name__, str(e)[:150])
            return
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            cost[0] += r["meta"]["cost_usd"] or 0
            unans[0] = 0 if r["answered"] else unans[0] + 1
            if unans[0] >= 3:
                stop[0] = True
                print("  STOP: three unanswered calls in a row", r["meta"].get("stop_reason"))
            if spent() > CAP_USD - 0.3:
                stop[0] = True
                print("  STOP: budget")

    with Pool(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  ${cost[0]:.2f}", flush=True)
    R = read(out)
    print(f"done: ${cost[0]:.2f}; file has {len(R)} answers, unanswered {sum(not r['answered'] for r in R)} "
          f"{[r['meta'].get('stop_reason') for r in R if not r['answered']][:5]}; all extra jobs ${spent():.2f}")


def cost():
    for job in JOBS:
        R = read(out_of(job))
        print(f"{job:9s} {JOBS[job][0]:20s} {len(R):4d} calls  unanswered {sum(not r['answered'] for r in R):3d}  "
              f"${sum(r['meta'].get('cost_usd') or 0 for r in R):.2f}")
    print(f"total ${spent():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--job", required=True, choices=list(JOBS))
    r.add_argument("--limit", type=int, default=0); r.add_argument("--workers", type=int, default=8)
    sub.add_parser("cost")
    a = ap.parse_args()
    run(a.job, a.limit, 1 if a.limit else a.workers) if a.cmd == "run" else cost()
