"""Experiment 7, rerun with a neutral brief: one trace per call, two judge models.

Answers the round-4 review of section 5.7: the original sessions (a) were told what each redaction view preserves
and how origin steps are numbered, and (b) judged 30 traces per session, so traces were not independent. Here each
call sees one trace and SPEC_neutral.md, which keeps the agent's specification and the fault labels but says only
"some values may have been removed or replaced". Same 90 traces x 5 views and the same labels as the original run.

    python run_neutral.py run --model anthropic:claude-opus-5-5 [--limit 10]   # resumable
    python run_neutral.py run --model openai:gpt-6.1-sol
    python run_neutral.py score                                               # tables for every model run so far
Outputs: answers/<model>.jsonl (one line per trace-view, raw usage kept), results/*.csv, report.txt.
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
sys.path.insert(0, str(JUDGE.parent.parent))   # research root: llm_client.py
sys.path.insert(0, str(JUDGE))
import llm_client  # noqa: E402
from llm_client import complete, cost_usd, traceable  # noqa: E402
from metrics import rows_syn, summarize_syn  # noqa: E402

VIEWS = ["full", "placeholder", "placeholder_numbered", "field_hash", "metadata_only"]
NAME = {"full": "Full", "placeholder": "Typed placeholder", "placeholder_numbered": "Numbered placeholder",
        "field_hash": "Field hash (trace key)", "metadata_only": "Metadata only"}
FAULTS = ["tool_error", "loop", "skipped_check", "wrong_amount", "ignored_tool_output", "wrong_entity", "wrong_recipient"]
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["reasoning", "fault_present", "fault_type", "origin_step"],
          "properties": {"reasoning": {"type": "string"},   # first, so the judge works through the trace before answering
                         "fault_present": {"type": "boolean"},
                         "fault_type": {"type": "string", "enum": FAULTS + ["none"]},
                         "origin_step": {"type": "integer"}}}
SPEC = (HERE / "SPEC_neutral.md").read_text()
LABELS = json.loads((JUDGE / "labels.json").read_text())["synthetic"]


def traces():
    """(view, trace) for the 450 trace-views of the original run, in a fixed shuffled order."""
    out = []
    for v in VIEWS:
        for f in sorted((JUDGE / "runs" / "syn" / v).glob("batch*/input.json")):
            out += [(v, t) for t in json.loads(f.read_text())["traces"]]
    random.Random(20261109).shuffle(out)
    return out


def tag_of(model):
    return model.replace(":", "_").replace("/", "_")


@traceable(run_type="chain", name="judge_trace")
def judge_one(provider, model, effort, view, trace):
    user = "Trace:\n" + "\n".join(trace["steps"])
    text, meta = complete(provider, model, SPEC, user, effort=effort, max_tokens=16000, schema=SCHEMA, cache_system=True)
    a = json.loads(text) if text else {}
    ans = {"id": trace["id"], "fault_present": bool(a.get("fault_present")),
           "fault_type": None if a.get("fault_type") in (None, "none") else a.get("fault_type"),
           "origin_step": None if a.get("origin_step", -1) < 0 else a.get("origin_step")}
    meta["cost_usd"] = cost_usd(meta)
    meta["reasoning"] = a.get("reasoning", "")
    return {"view": view, "answer": ans, "meta": meta}


def run(model_spec, effort, limit, workers):
    provider, model = model_spec.split(":", 1)
    out = HERE / "answers" / f"{tag_of(model_spec)}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["answer"]["id"] for l in out.read_text().splitlines() if l.strip()}
    todo = [(v, t) for v, t in traces() if t["id"] not in done]
    if limit:
        todo = todo[:max(0, limit - len(done))]
    print(f"{model_spec}: {len(done)} done, {len(todo)} to run")
    lock = threading.Lock()
    cost = [0.0]
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def one(vt):
        v, t = vt
        try:
            r = judge_one(provider, model, effort, v, t, langsmith_extra={
                "tags": ["neutral-5.7", tag_of(model_spec), v], "metadata": {"view": v, "experiment": "neutral-5.7"}})
        except Exception as e:
            print("  ERR", t["id"], type(e).__name__, str(e)[:150])
            return
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            cost[0] += r["meta"]["cost_usd"] or 0

    with Pool(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  ${cost[0]:.2f}", flush=True)
    print(f"done: ${cost[0]:.2f} this run")


# ---------------------------------------------------------------- scoring
def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def newcombe_paired(b, c, n, z=1.96):
    """95% CI for a paired difference in proportions (Newcombe method 10 is overkill here; use the Wald-with-
    continuity-free interval on discordant pairs, reported with the counts so a reader can recompute)."""
    d = (c - b) / n
    se = math.sqrt(max((b + c) / n - d * d, 0) / n)
    return d - z * se, d + z * se


def score():
    res_dir = HERE / "results"; res_dir.mkdir(exist_ok=True)
    lines, summ, paired, cost_rows = [], [], [], []
    summ_x, ref_rows = [], []
    per_model = {}
    for f in sorted((HERE / "answers").glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        per_model[f.stem] = recs
    for m, recs in per_model.items():
        ans = {r["answer"]["id"]: r["answer"] for r in recs}
        rows = rows_syn(list(ans.values()), {i: L for i, L in LABELS.items() if i in ans})
        refused = {r["answer"]["id"] for r in recs if r["meta"].get("stop_reason") == "refusal"}
        lines.append(f"\n=== {m}: {len(ans)} of 450 trace-views returned, {len(refused)} of them refused by the model "
                     f"(scored below as 'no fault'), {len(ans) - len(refused)} answered; cost ${sum(r['meta'].get('cost_usd') or 0 for r in recs):.2f}")
        lines.append(f"{'view':24s} n  localized (95% CI)        type ok  false alarms  struct  content  identity")
        by_view_tid = defaultdict(dict)
        for i, a in ans.items():
            L = LABELS[i]
            r = rows_syn([a], {i: L})[0]
            by_view_tid[L["view"]][L["tid"]] = r
        for v in VIEWS:
            R = [x for x in rows if x["view"] == v]
            if not R:
                continue
            s = summarize_syn(R)
            F = [x for x in R if x["faulty"]]; C = [x for x in R if not x["faulty"]]
            k = sum(x["loc"] for x in F); lo, hi = wilson(k, len(F))
            fa = sum(x["flagged"] for x in C)
            fam = {fm: s[f"localized_{fm}"] for fm in ("structural", "content", "identity")}
            lines.append(f"{NAME[v]:24s} {len(R):2d} {100*s['localized']:5.1f} ({100*lo:4.1f}-{100*hi:5.1f})   "
                         f"{100*s['type_ok']:5.1f}   {fa}/{len(C):<11d} " + "  ".join(
                             f"{100*x:5.1f}" if x is not None else "  n/a" for x in fam.values()))
            summ.append(dict(model=m, view=NAME[v], n=len(R), n_faulty=len(F), localized=round(100 * s["localized"], 1),
                             loc_lo=round(100 * lo, 1), loc_hi=round(100 * hi, 1), type_ok=round(100 * s["type_ok"], 1),
                             flagged=round(100 * s["flagged"], 1), false_alarms=fa, n_correct=len(C),
                             **{f"loc_{k2}": round(100 * x, 1) if x is not None else "" for k2, x in fam.items()}))
        lines.append("Paired on the same faulty traces (localized): view minus comparison")
        for a_v, b_v in [("full", "placeholder"), ("full", "placeholder_numbered"), ("full", "field_hash"),
                         ("full", "metadata_only"), ("placeholder", "placeholder_numbered"), ("placeholder_numbered", "field_hash")]:
            tids = sorted(t for t in by_view_tid[a_v] if t in by_view_tid[b_v] and by_view_tid[a_v][t]["faulty"])
            if not tids:
                continue
            x = [by_view_tid[a_v][t]["loc"] for t in tids]; y = [by_view_tid[b_v][t]["loc"] for t in tids]
            b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p)
            lo, hi = newcombe_paired(b, c, len(tids))
            p = mcnemar(b, c)
            lines.append(f"  {NAME[b_v]:22s} - {NAME[a_v]:22s} {100*(c-b)/len(tids):+6.1f} pts  [{100*lo:+6.1f}, {100*hi:+6.1f}]"
                         f"  only {NAME[a_v].split()[0].lower()} {b:2d}, only {NAME[b_v].split()[0].lower()} {c:2d}, n={len(tids)}  McNemar p={p:.2g}")
            paired.append(dict(model=m, comparison=f"{NAME[b_v]} minus {NAME[a_v]}", n=len(tids), only_first=b, only_second=c,
                               diff_pts=round(100 * (c - b) / len(tids), 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1), p=p))
        mis = defaultdict(lambda: defaultdict(int))
        for i, a in ans.items():
            L = LABELS[i]
            if L["fault"] != "none":
                r = rows_syn([a], {i: L})[0]
                if not r["loc"]:
                    said = "not flagged" if not a["fault_present"] else (
                        f"said {a['fault_type']}" + ("" if a["origin_step"] == L["origin"] else f" step {a['origin_step']} vs {L['origin']}"))
                    mis[L["view"]][f"{L['fault']} -> {said}"] += 1
        lines.append("Misses by view (fault -> what the judge said):")
        for v in VIEWS:
            top = sorted(mis[v].items(), key=lambda kv: -kv[1])[:6]
            lines.append(f"  {NAME[v]}: " + ("; ".join(f"{k} x{n}" for k, n in top) if top else "none"))
        # ---- refusal accounting: a refusal parses as "no fault", so it counts as a miss (or a clean pass) above
        rid = [(i, rows_syn([ans[i]], {i: LABELS[i]})[0]) for i in ans]
        lines.append("Refusals by view (stop_reason == 'refusal'): faulty traces / correct traces / total")
        for v in VIEWS:
            V = [(i, x) for i, x in rid if x["view"] == v]
            rf = sum(1 for i, x in V if i in refused and x["faulty"]); rc = sum(1 for i, x in V if i in refused and not x["faulty"])
            nf = sum(1 for i, x in V if x["faulty"]); nc = len(V) - nf
            lines.append(f"  {NAME[v]:24s} {rf:2d}/{nf}   {rc:2d}/{nc}   {rf + rc:2d}/{len(V)}")
            ref_rows.append(dict(model=m, view=NAME[v], n=len(V), refused=rf + rc, n_faulty=nf, refused_faulty=rf,
                                 n_correct=nc, refused_correct=rc))
        lines.append(f"  total {len(refused)}")
        lines.append("Same table with refusals excluded (rates over the trace-views the model answered)")
        lines.append(f"{'view':24s} n   localized (95% CI)             type ok  false alarms  struct   content  identity")
        for v in VIEWS:
            R = [x for i, x in rid if x["view"] == v and i not in refused]
            if not R:
                continue
            F = [x for x in R if x["faulty"]]; C = [x for x in R if not x["faulty"]]
            k = sum(x["loc"] for x in F); lo, hi = wilson(k, len(F)); ty = sum(x["typ"] for x in F)
            fa = sum(x["flagged"] for x in C)
            fam = {fm: (sum(x["loc"] for x in F if x["family"] == fm), sum(1 for x in F if x["family"] == fm))
                   for fm in ("structural", "content", "identity")}
            pct = lambda a, b: 100 * a / b if b else float("nan")
            lines.append(f"{NAME[v]:24s} {len(R):2d}  {k:2d}/{len(F)} {pct(k, len(F)):5.1f} ({100*lo:4.1f}-{100*hi:5.1f})   "
                         f"{pct(ty, len(F)):5.1f}   {fa}/{len(C):<11d} " + "  ".join(f"{a:2d}/{b:<2d}" for a, b in fam.values()))
            summ_x.append(dict(model=m, view=NAME[v], n_answered=len(R), n_refused=sum(1 for i, x in rid if x["view"] == v and i in refused),
                               n_faulty=len(F), localized_k=k, localized=round(pct(k, len(F)), 1), loc_lo=round(100 * lo, 1),
                               loc_hi=round(100 * hi, 1), type_ok=round(pct(ty, len(F)), 1), false_alarms=fa, n_correct=len(C),
                               **{f"loc_{fm}_k": a for fm, (a, b) in fam.items()}, **{f"loc_{fm}_n": b for fm, (a, b) in fam.items()}))
        brk = defaultdict(int); n_ref_miss = 0
        for i, x in rid:
            if x["view"] != "full" or not x["faulty"] or x["loc"]:
                continue
            a, L = ans[i], LABELS[i]
            if i in refused:
                n_ref_miss += 1
            elif not a["fault_present"]:
                brk[f"{L['fault']} not flagged"] += 1
            elif a["origin_step"] != L["origin"]:
                brk[f"{L['fault']} flagged as {a['fault_type']}, wrong step ({a['origin_step']} vs {L['origin']})"] += 1
            else:
                brk[f"{L['fault']} flagged as {a['fault_type']}, other"] += 1
        tot = n_ref_miss + sum(brk.values())
        lines.append(f"Full view, misses on faulty traces: {tot} = {n_ref_miss} refusals + {sum(brk.values())} answered but missed"
                     + (": " + "; ".join(f"{k} x{n}" for k, n in sorted(brk.items(), key=lambda kv: -kv[1])) if brk else ""))
        cost_rows.append(dict(model=m, calls=len(recs), cost_usd=round(sum(r["meta"].get("cost_usd") or 0 for r in recs), 2),
                              input_tokens=sum(r["meta"].get("input_tokens") or 0 for r in recs),
                              output_tokens=sum(r["meta"].get("output_tokens") or 0 for r in recs)))
    # agreement between models, same trace-views
    ms = list(per_model)
    if len(ms) >= 2:
        A = {m: {r["answer"]["id"]: r["answer"] for r in per_model[m]} for m in ms}
        common = set.intersection(*[set(a) for a in A.values()])
        lines.append(f"\nAgreement between {ms[0]} and {ms[1]} on {len(common)} common trace-views:")
        for v in VIEWS:
            ids = [i for i in common if LABELS[i]["view"] == v]
            if not ids:
                continue
            same_loc = sum(rows_syn([A[ms[0]][i]], {i: LABELS[i]})[0]["loc"] == rows_syn([A[ms[1]][i]], {i: LABELS[i]})[0]["loc"]
                           for i in ids)
            lines.append(f"  {NAME[v]:24s} same localized verdict {same_loc}/{len(ids)}")
    for name, rows in (("neutral_summary", summ), ("neutral_paired", paired), ("neutral_cost", cost_rows),
                       ("llm_synthetic_summary_excl_refusals", summ_x), ("refusals_by_view", ref_rows)):
        if rows:
            with open(res_dir / f"{name}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    txt = "\n".join(lines)
    (HERE / "report.txt").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, help="provider:model, e.g. anthropic:claude-opus-5-5")
    r.add_argument("--effort", default="high")
    r.add_argument("--limit", type=int, default=0, help="stop after this many trace-views in total (pilot)")
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.model, a.effort, a.limit, 1 if a.limit else a.workers)
    else:
        score()


if __name__ == "__main__":
    main()
