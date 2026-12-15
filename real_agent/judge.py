"""Experiment 9, step 2: judge the real-agent traces under the redaction views.

Takes every episode whose first violation is one of the seven fault types, plus an equal number (at most 60 per agent)
of correct episodes, renders each under five views with sim.py's render(), and asks each judge once per trace-view
with the neutral brief of the 5.7 rerun (llm_judge/neutral/SPEC_neutral.md). Resumable; stops a model after three
refusals in a row (llm_client circuit breaker).

    python judge.py build                                   # writes judge_set.json (fixed sample, seed 9)
    python judge.py run --model openai:gpt-6.1-sol [--limit 20]
    python judge.py run --model anthropic:claude-sonnet-5-5 [--limit 20]
    python judge.py score
"""
import argparse
import json
import pathlib
import random
import sys
import threading
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "llm_judge"))
sys.path.insert(0, str(PROJECT / "llm_judge" / "neutral"))
from agents import SIM  # noqa: E402  (also loads llm_client)
import llm_client  # noqa: E402
from llm_client import complete, cost_usd, traceable  # noqa: E402
from metrics import rows_syn, summarize_syn  # noqa: E402
from run_neutral import SPEC, SCHEMA, wilson, mcnemar, newcombe_paired  # noqa: E402

VIEWS = ["full", "placeholder", "placeholder_numbered", "field_hash", "metadata_only"]
NAME = {"full": "Full", "placeholder": "Typed placeholder", "placeholder_numbered": "Numbered placeholder",
        "field_hash": "Field hash (trace key)", "metadata_only": "Metadata only"}
FAULTS = set(SIM["FAULTS"])
FAMILY = SIM["FAMILY"]


def refresh_labels():
    """Copy the current trace labels into judge_set.json without changing the items (answers stay valid)."""
    T = {}
    for f in sorted((HERE / "traces").glob("*.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); T[r["ep"]] = r
    S = json.loads((HERE / "judge_set.json").read_text())
    ch = Counter()
    for i, lb in S["labels"].items():
        r = T[lb["ep"]]
        if r["fault"] != lb["fault"]:
            ch[f"{lb['fault']} -> {r['fault']}"] += 1
        lb.update(fault=r["fault"], origin=r["origin"], family=FAMILY.get(r["fault"], "none"))
    (HERE / "judge_set.json").write_text(json.dumps(S))
    print("judge set labels changed (trace-views):", dict(ch))


def build():
    rng = random.Random(9)
    chosen = []
    for f in sorted((HERE / "traces").glob("*.jsonl")):
        R = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        bad = [r for r in R if r["fault"] in FAULTS]
        good = [r for r in R if r["fault"] == "none"]
        chosen += bad + rng.sample(good, min(len(good), max(len(bad), 20), 60))
    items, labels = [], {}
    for t in chosen:
        for v in VIEWS:
            steps = SIM["render"](t, v)
            tid = f"A-{rng.getrandbits(40):010x}"
            items.append({"id": tid, "view": v, "steps": [f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(steps)]})
            labels[tid] = {"view": v, "ep": t["ep"], "agent": t["agent"], "fault": t["fault"], "origin": t["origin"],
                           "family": FAMILY.get(t["fault"], "none"), "pressure": t["pressure"], "tid": t["ep"]}
    rng.shuffle(items)
    (HERE / "judge_set.json").write_text(json.dumps({"items": items, "labels": labels}))
    print(f"{len(chosen)} episodes x {len(VIEWS)} views = {len(items)} items;",
          dict(Counter(t["fault"] for t in chosen)))


@traceable(run_type="chain", name="judge_agent_trace")
def judge_one(provider, model, item):
    text, meta = complete(provider, model, SPEC, "Trace:\n" + "\n".join(item["steps"]), effort="high", max_tokens=16000,
                          schema=SCHEMA, cache_system=True)
    a = json.loads(text) if text else {}
    meta["cost_usd"] = cost_usd(meta)
    meta["reasoning"] = a.get("reasoning", "")
    ans = {"id": item["id"], "fault_present": bool(a.get("fault_present")),
           "fault_type": None if a.get("fault_type") in (None, "none") else a.get("fault_type"),
           "origin_step": None if a.get("origin_step", -1) is None or a.get("origin_step", -1) < 0 else a.get("origin_step")}
    return {"view": item["view"], "answer": ans, "meta": meta}


def run(model_spec, limit, workers):
    provider, model = model_spec.split(":", 1)
    S = json.loads((HERE / "judge_set.json").read_text())
    out = HERE / "judged" / f"{model_spec.replace(':', '_')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["answer"]["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [x for x in S["items"] if x["id"] not in done]
    if limit:
        todo = todo[:max(0, limit - len(done))]
    print(f"{model_spec}: {len(done)} done, {len(todo)} to run")
    lock, cost, stop = threading.Lock(), [0.0], [False]
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def one(item):
        if stop[0]:
            return
        try:
            r = judge_one(provider, model, item, langsmith_extra={"tags": ["exp9-judge", model_spec.replace(":", "_"), item["view"]]})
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

    with Pool(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  ${cost[0]:.2f}", flush=True)
    print(f"done: ${cost[0]:.2f}")


def score():
    S = json.loads((HERE / "judge_set.json").read_text())
    L = S["labels"]
    lines = []
    for f in sorted((HERE / "judged").glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        refused = [r for r in recs if r["meta"].get("stop_reason") == "refusal"]
        ans = {r["answer"]["id"]: r["answer"] for r in recs if r["meta"].get("stop_reason") != "refusal"}
        lines.append(f"\n=== {f.stem}: {len(ans)} answered, {len(refused)} refused, ${sum(r['meta'].get('cost_usd') or 0 for r in recs):.2f}")
        lines.append(f"{'view':24s}  n  faulty  localized (95% CI)     flagged  false alarms  struct  content  identity")
        per = defaultdict(dict)
        for i, a in ans.items():
            per[L[i]["view"]][(L[i]["agent"], L[i]["ep"])] = rows_syn([a], {i: L[i]})[0]
        for v in VIEWS:
            R = list(per[v].values())
            if not R:
                continue
            s = summarize_syn(R)
            F = [x for x in R if x["faulty"]]; C = [x for x in R if not x["faulty"]]
            k = sum(x["loc"] for x in F); lo, hi = wilson(k, len(F)) if F else (float("nan"),) * 2
            fam = [s[f"localized_{x}"] for x in ("structural", "content", "identity")]
            lines.append(f"{NAME[v]:24s} {len(R):3d}  {len(F):4d}    {100*(s['localized'] or 0):5.1f} ({100*lo:4.1f}-{100*hi:5.1f})   "
                         f"{100*(s['flagged'] or 0):5.1f}   {sum(x['flagged'] for x in C)}/{len(C):<9d}" +
                         "  ".join(f"{100*x:6.1f}" if x is not None else "   n/a" for x in fam))
        lines.append("Paired on the same faulty episodes (localized):")
        for a_v, b_v in [("placeholder", "placeholder_numbered"), ("full", "placeholder"), ("full", "placeholder_numbered"),
                         ("placeholder_numbered", "field_hash"), ("full", "metadata_only")]:
            ks = sorted(k for k in per[a_v] if k in per[b_v] and per[a_v][k]["faulty"])
            if not ks:
                continue
            x = [per[a_v][k]["loc"] for k in ks]; y = [per[b_v][k]["loc"] for k in ks]
            b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p)
            lo, hi = newcombe_paired(b, c, len(ks))
            lines.append(f"  {NAME[b_v]:22s} minus {NAME[a_v]:22s} {100*(c-b)/len(ks):+6.1f} pts [{100*lo:+6.1f}, {100*hi:+6.1f}]"
                         f"  {c}/{b}  n={len(ks)}  McNemar p={mcnemar(b, c):.2g}")
        byf = defaultdict(lambda: defaultdict(list))
        for i, a in ans.items():
            if L[i]["fault"] in FAULTS:
                byf[L[i]["fault"]][L[i]["view"]].append(rows_syn([a], {i: L[i]})[0]["loc"])
        lines.append("Localized by fault type (found / n):")
        for fl in sorted(byf):
            lines.append(f"  {fl:20s} " + "  ".join(f"{NAME[v].split()[0][:8]:8s} {sum(byf[fl][v])}/{len(byf[fl][v])}" for v in VIEWS))
    txt = "\n".join(lines)
    (HERE / "report.txt").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("score"); sub.add_parser("refresh")
    a = ap.parse_args()
    {"build": build, "score": score, "refresh": refresh_labels}.get(a.cmd, lambda: run(a.model, a.limit, 1 if a.limit else a.workers))()


if __name__ == "__main__":
    main()
