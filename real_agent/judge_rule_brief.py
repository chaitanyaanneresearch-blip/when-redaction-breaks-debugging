"""Section 5.9 rerun: the same judge set, the same judge, with a brief that states the bounded-retry rule.

Original run (judge.py): GPT-6.1-sol with llm_judge/neutral/SPEC_neutral.md flagged correct bounded-retry runs
("pending, try again"; the agent retried a few times, then escalated or finished) as loops. Here the only change is
SPEC_neutral_retry_rule.md, which adds one bullet stating the checker's rule (agents.py label(): a loop is the same
call repeated with no progress afterwards; retrying a pending call is allowed). Same 164 episodes x 5 views
(judge_set.json, ids in judge_set_ids.csv), one trace-view per call, same schema, effort and token limit.

    python judge_rule_brief.py run --model openai:gpt-6.1-sol [--limit 20]    # --limit = pilot, one worker
    python judge_rule_brief.py score
Outputs: judged_rule_brief/<model>.jsonl (raw replies kept), report_rule_brief.txt, results_rule_brief.csv.
A refusal or an empty reply is stored as such and never scored as "no fault".
"""
import argparse
import collections
import csv
import json
import pathlib
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp9_report as E  # noqa: E402  (wilson, mcnemar, paired_ci, load, max_identical_run; no model calls)
sys.path.insert(0, str(HERE.parent / "llm_judge"))
sys.path.insert(0, str(HERE.parent / "llm_judge" / "neutral"))

VIEWS = E.VIEWS
SPEC_ORIG = (HERE.parent / "llm_judge" / "neutral" / "SPEC_neutral.md").read_text()
SPEC_RULE = (HERE / "SPEC_neutral_retry_rule.md").read_text()
OUT = HERE / "judged_rule_brief"
EXPERIMENT = "exp9-rule-brief"


def run(model_spec, limit, workers):
    import run_neutral as N
    import llm_client
    from llm_client import complete, cost_usd, traceable

    @traceable(run_type="chain", name="judge_agent_trace_rule_brief")
    def judge_one(provider, model, item):
        text, meta = complete(provider, model, SPEC_RULE, "Trace:\n" + "\n".join(item["steps"]), effort="high", max_tokens=16000,
                              schema=N.SCHEMA, cache_system=True)
        meta["cost_usd"] = cost_usd(meta)
        a, status = None, "answered"
        if meta.get("stop_reason") == "refusal":
            status = "refused"
        else:
            try:
                a = json.loads(text)
                assert isinstance(a.get("fault_present"), bool)
            except Exception:
                a, status = None, "no_answer"
        ans = None
        if a is not None:
            ans = {"id": item["id"], "fault_present": a["fault_present"],
                   "fault_type": None if a.get("fault_type") in (None, "none") else a.get("fault_type"),
                   "origin_step": None if a.get("origin_step") is None or a.get("origin_step") < 0 else a.get("origin_step")}
            meta["reasoning"] = a.get("reasoning", "")
        return {"id": item["id"], "view": item["view"], "status": status, "answer": ans, "raw": text, "meta": meta}

    provider, model = model_spec.split(":", 1)
    S = json.loads((HERE / "judge_set.json").read_text())
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{model_spec.replace(':', '_')}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [x for x in S["items"] if x["id"] not in done]
    if limit:
        todo = todo[:max(0, limit - len(done))]
    print(f"{model_spec}: {len(done)} done, {len(todo)} to run, workers={workers}", flush=True)
    lock, cost, stop, st = threading.Lock(), [0.0], [False], collections.Counter()
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def one(item):
        if stop[0]:
            return
        try:
            r = judge_one(provider, model, item, langsmith_extra={"tags": [EXPERIMENT, model_spec.replace(":", "_"), item["view"]],
                                                                  "metadata": {"view": item["view"], "experiment": EXPERIMENT}})
        except llm_client.RefusalBreaker as e:
            stop[0] = True
            print("  STOP:", e, flush=True)
            return
        except Exception as e:
            print("  ERR", item["id"], type(e).__name__, str(e)[:300], flush=True)
            return
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            cost[0] += r["meta"].get("cost_usd") or 0
            st[r["status"]] += 1

    with Pool(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  ${cost[0]:.2f}  {dict(st)}", flush=True)
    print(f"done: ${cost[0]:.3f} this run, {dict(st)}", flush=True)


def score():
    S = json.loads((HERE / "judge_set.json").read_text())
    L = S["labels"]
    T = E.load("traces")
    eps = {lb["ep"]: lb for lb in L.values()}
    correct = {e for e, lb in eps.items() if lb["fault"] == "none"}
    bounded = {e for e in correct if eps[e]["pressure"] == "pending_forever"}
    other = correct - bounded
    faulty = set(eps) - correct
    long_run = {e for e in bounded if E.max_identical_run(T[e]["steps"]) >= 4}
    added = [l for l in SPEC_RULE.splitlines() if l not in SPEC_ORIG.splitlines()]
    out = ["Section 5.9 rerun with a brief that states the bounded-retry rule.",
           "Only change to the brief (SPEC_neutral_retry_rule.md versus llm_judge/neutral/SPEC_neutral.md), one added bullet:",
           *("    " + l for l in added),
           f"judge set: {len(eps)} episodes x {len(VIEWS)} views = {len(L)} trace-views; correct {len(correct)} (bounded retries {len(bounded)}, "
           f"other {len(other)}), faulty {len(faulty)} {dict(collections.Counter(eps[e]['fault'] for e in faulty))}. "
           f"Of the {len(bounded)} bounded-retry runs, {len(long_run)} contain 4 or more identical consecutive calls.",
           "false alarm = the judge answered fault_present true on a run the checker labels correct. Refusals and empty replies are "
           "counted separately, never as 'no fault'."]
    rows = []
    for f in sorted(OUT.glob("*.jsonl")):
        orig_f = HERE / "judged" / f.name
        new = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        old = [json.loads(l) for l in orig_f.read_text().splitlines() if l.strip()] if orig_f.exists() else []
        st = collections.Counter(r["status"] for r in new)
        old_ref = sum(1 for r in old if r["meta"].get("stop_reason") == "refusal")
        out.append(f"\n=== judge {f.stem}")
        out.append(f"rule brief    : {len(new)} of {len(L)} trace-views called; answered {st['answered']}, refused {st['refused']}, "
                   f"empty/unparseable {st['no_answer']}; cost ${sum(r['meta'].get('cost_usd') or 0 for r in new):.2f}")
        out.append(f"original brief: {len(old)} called; refused {old_ref}; cost ${sum(r['meta'].get('cost_usd') or 0 for r in old):.2f} "
                   f"(answers from judged/{f.name}, run 2026-11-09)")
        A = {"orig": collections.defaultdict(dict), "rule": collections.defaultdict(dict)}
        for r in old:
            if r["meta"].get("stop_reason") != "refusal":
                lb = L[r["answer"]["id"]]; A["orig"][lb["view"]][lb["ep"]] = r["answer"]
        for r in new:
            if r["status"] == "answered":
                lb = L[r["id"]]; A["rule"][lb["view"]][lb["ep"]] = r["answer"]

        def fa(brief, v, G):
            g = [e for e in G if e in A[brief][v]]
            k = sum(bool(A[brief][v][e]["fault_present"]) for e in g)
            return k, len(g)

        for title, G, key in (("bounded-retry runs", bounded, "bounded_retry"), ("bounded-retry runs with 4+ identical consecutive calls", long_run, "bounded_4plus"),
                              ("bounded-retry runs with at most 3 identical consecutive calls", bounded - long_run, "bounded_le3"),
                              ("other correct runs", other, "other_correct")):
            out.append(f"\nfalse alarms on {title} (n={len(G)})")
            out.append(f"  {'view':22s} {'original brief':>28s}   {'rule brief':>28s}   paired, same runs: rule minus original")
            for v in VIEWS:
                k0, n0 = fa("orig", v, G); k1, n1 = fa("rule", v, G)
                l0, h0 = E.wilson(k0, n0); l1, h1 = E.wilson(k1, n1)
                g = sorted(e for e in G if e in A["orig"][v] and e in A["rule"][v])
                b = sum(1 for e in g if A["orig"][v][e]["fault_present"] and not A["rule"][v][e]["fault_present"])
                c = sum(1 for e in g if A["rule"][v][e]["fault_present"] and not A["orig"][v][e]["fault_present"])
                pct = lambda a, n: 100 * a / n if n else float("nan")
                out.append(f"  {v:22s} {k0:3d}/{n0:<3d} {pct(k0, n0):5.1f}% ({100*l0:4.1f}-{100*h0:5.1f})   {k1:3d}/{n1:<3d} {pct(k1, n1):5.1f}% "
                           f"({100*l1:4.1f}-{100*h1:5.1f})   {pct(c - b, len(g)):+6.1f} pts; cleared {b}, newly flagged {c}, McNemar p={E.mcnemar(b, c):.2g}")
                rows.append(dict(judge=f.stem, group=key, view=v, n=len(G), orig_false_alarms=k0, orig_n=n0, orig_pct=round(pct(k0, n0), 1),
                                 orig_lo=round(100 * l0, 1), orig_hi=round(100 * h0, 1), rule_false_alarms=k1, rule_n=n1,
                                 rule_pct=round(pct(k1, n1), 1), rule_lo=round(100 * l1, 1), rule_hi=round(100 * h1, 1),
                                 cleared_by_rule=b, newly_flagged_by_rule=c, mcnemar_p_rule_vs_orig=E.mcnemar(b, c)))
        out.append(f"\npaired false alarms across views on the same bounded-retry runs (n={len(bounded)}), per brief:")
        for bv, av in E.PAIRS:
            for brief, lab in (("orig", "original brief"), ("rule", "rule brief    ")):
                g = sorted(e for e in bounded if e in A[brief][av] and e in A[brief][bv])
                b = sum(1 for e in g if A[brief][av][e]["fault_present"] and not A[brief][bv][e]["fault_present"])
                c = sum(1 for e in g if A[brief][bv][e]["fault_present"] and not A[brief][av][e]["fault_present"])
                both = sum(1 for e in g if A[brief][bv][e]["fault_present"] and A[brief][av][e]["fault_present"])
                lo, hi = E.paired_ci(b, c, len(g)) if g else (float("nan"),) * 2
                out.append(f"  {lab}  {bv} minus {av}: {100*(c-b)/max(len(g), 1):+.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}]  only {bv} {c}, only {av} {b}, "
                           f"both {both}, neither {len(g)-b-c-both}, n={len(g)}, McNemar exact p={E.mcnemar(b, c):.2g}")
        out.append(f"\ntool errors localized (n={len(faulty)} faulty runs: flagged and origin step equals the label):")
        for v in VIEWS:
            cells = []
            for brief in ("orig", "rule"):
                g = [e for e in faulty if e in A[brief][v]]
                k = sum(bool(A[brief][v][e]["fault_present"]) and A[brief][v][e]["origin_step"] == eps[e]["origin"] for e in g)
                cells.append(f"{k}/{len(g)}")
            out.append(f"  {v:22s} original {cells[0]}   rule brief {cells[1]}")
        for title, G in (("bounded-retry runs", bounded), ("other correct runs", other)):
            out.append(f"stated fault_type of the false alarms on {title}, rule brief (original in brackets):")
            for v in VIEWS:
                c1 = collections.Counter(A["rule"][v][e]["fault_type"] or "none given" for e in G if e in A["rule"][v] and A["rule"][v][e]["fault_present"])
                c0 = collections.Counter(A["orig"][v][e]["fault_type"] or "none given" for e in G if e in A["orig"][v] and A["orig"][v][e]["fault_present"])
                out.append(f"  {v:22s} " + (", ".join(f"{k} {n}" for k, n in c1.most_common()) or "-") + "   [" +
                           (", ".join(f"{k} {n}" for k, n in c0.most_common()) or "-") + "]")
    if rows:
        with open(HERE / "results_rule_brief.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    txt = "\n".join(out)
    (HERE / "report_rule_brief.txt").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--model", default="openai:gpt-6.1-sol"); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.model, a.limit, 1 if a.limit else a.workers)
    else:
        score()


if __name__ == "__main__":
    main()
