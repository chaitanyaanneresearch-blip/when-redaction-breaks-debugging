"""Section 5.7 at a larger identity-fault sample, with judges of different sizes.

The neutral-brief run has 20 identity faults per view. Here: a fresh corpus from sim.py (seed 20261112, 4,000 traces),
from which 50 wrong_entity + 50 wrong_recipient + 50 correct traces are sampled (seed 20261112), one trace per user,
no user, customer id, name or email shared with the 90 traces already judged. Each trace is rendered as full, typed
placeholder and numbered placeholder (sim.py's render(), simulated detector as in the paper) and judged once per view
with SPEC_neutral.md, one trace per call, same answer schema as run_neutral.py.

    python run_identity_scale.py build
    python run_identity_scale.py run --model openai:gpt-6.1-sol [--limit 20]     # --limit = pilot, one worker
    python run_identity_scale.py run --model openai:gpt-6-luna
    python run_identity_scale.py run --model anthropic:claude-haiku-5-5
    python run_identity_scale.py score
A refusal (stop_reason "refusal") or an empty / unparseable reply is stored as such and is never scored as "no fault".
A run stops for good after 3 refusals in a row (llm_client breaker) and the model is reported as dropped.
Outputs: answers_identity_scale/inputs.json, labels.json, <model>.jsonl; results/identity_scale_*.csv;
         report_identity_scale.txt.
"""
import argparse
import collections
import contextlib
import csv
import io
import json
import pathlib
import random
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_neutral as N  # noqa: E402  (SPEC, SCHEMA, statistics; also puts llm_client on the path)
import llm_client  # noqa: E402
from llm_client import complete, cost_usd, traceable  # noqa: E402

SEED = 20261112
OUT = HERE / "answers_identity_scale"
VIEWS = ["full", "placeholder", "placeholder_numbered"]
NAME = {"full": "Full", "placeholder": "Typed placeholder", "placeholder_numbered": "Numbered placeholder"}
PER = {"wrong_entity": 50, "wrong_recipient": 50, "none": 50}
EXPERIMENT = "identity-scale-5.7"


def build():
    import matplotlib
    matplotlib.use("Agg")
    src = (HERE.parent.parent / "sim.py").read_text()
    S = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src[:src.index("# %% [markdown]\n# ## 3. Privacy metrics")], S)
    old = S["corpus"]                                           # seed 7: the corpus the 90 judged traces came from
    judged = {L["tid"] for L in N.LABELS.values()}
    ban_uid = {old[t]["uid"] for t in judged}
    ban = set()
    for t in judged:
        p = old[t]["pii"]
        ban |= {str(p[k]).lower() for k in ("name", "email", "cid", "related_cid", "wrong_cid", "wrong_email") if p.get(k)}
    with contextlib.redirect_stdout(io.StringIO()):
        new, _ = S["make_corpus"](seed=SEED, n=4000)

    def clean(t):
        p = t["pii"]
        vals = {str(p[k]).lower() for k in ("name", "email", "cid", "related_cid", "wrong_cid", "wrong_email") if p.get(k)}
        return t["uid"] not in ban_uid and not (vals & ban)

    rnd = random.Random(SEED)
    pool = [t for t in new if clean(t)]
    rnd.shuffle(pool)
    sample, used = [], set()
    need = dict(PER)
    for t in pool:                                              # one trace per user
        if need.get(t["fault"], 0) > 0 and t["uid"] not in used:
            sample.append(t); used.add(t["uid"]); need[t["fault"]] -= 1
    assert not any(need.values()), need
    items, labels = [], {}
    for v in VIEWS:
        for t in sample:
            rid = "I-" + "".join(rnd.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))
            labels[rid] = dict(view=v, tid=t["tid"], uid=t["uid"], fault=t["fault"], origin=t["origin"], task=t["task"],
                               family=S["FAMILY"].get(t["fault"], "none"))
            items.append(dict(id=rid, view=v, steps=[f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(S["render"](t, v))]))
    rnd.shuffle(items)
    OUT.mkdir(exist_ok=True)
    for name, obj in (("inputs.json", items), ("labels.json", labels)):
        f = OUT / name
        if f.exists():
            raise SystemExit(f"{f} exists; not overwriting")
        f.write_text(json.dumps(obj))
    print(f"corpus seed {SEED}: {len(new)} traces, {len(pool)} with no user/id/name/email in common with the {len(judged)} judged traces")
    print(f"sample: {dict(collections.Counter(t['fault'] for t in sample))}, {len(used)} distinct users, {len(items)} trace-views")


def load():
    return json.loads((OUT / "inputs.json").read_text()), json.loads((OUT / "labels.json").read_text())


@traceable(run_type="chain", name="judge_identity_trace")
def judge_one(provider, model, effort, item):
    text, meta = complete(provider, model, N.SPEC, "Trace:\n" + "\n".join(item["steps"]), effort=effort, max_tokens=16000,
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
            a, status = None, "no_answer"                       # empty or unparseable reply; raw text kept below
    ans = None
    if a is not None:
        ans = {"id": item["id"], "fault_present": a["fault_present"],
               "fault_type": None if a.get("fault_type") in (None, "none") else a.get("fault_type"),
               "origin_step": None if a.get("origin_step") is None or a.get("origin_step") < 0 else a.get("origin_step")}
        meta["reasoning"] = a.get("reasoning", "")
    return {"id": item["id"], "view": item["view"], "status": status, "answer": ans, "raw": text, "meta": meta}


def run(model_spec, effort, limit, workers):
    provider, model = model_spec.split(":", 1)
    items, _ = load()
    out = OUT / f"{N.tag_of(model_spec)}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [x for x in items if x["id"] not in done]
    if limit:
        todo = todo[:max(0, limit - len(done))]
    print(f"{model_spec}: {len(done)} done, {len(todo)} to run, effort={effort}, workers={workers}", flush=True)
    lock, cost, stop, st = threading.Lock(), [0.0], [False], collections.Counter()
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def write(r):
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            cost[0] += (r["meta"].get("cost_usd") or 0)
            st[r["status"]] += 1

    def one(item):
        if stop[0]:
            return
        try:
            r = judge_one(provider, model, effort, item, langsmith_extra={
                "tags": [EXPERIMENT, N.tag_of(model_spec), item["view"]], "metadata": {"view": item["view"], "experiment": EXPERIMENT}})
        except llm_client.RefusalBreaker as e:
            first = not stop[0]
            stop[0] = True
            print("  STOP:", e, flush=True)
            if first and "in a row; stopping" in str(e):       # the refusal that tripped the breaker was a real, sent call
                write({"id": item["id"], "view": item["view"], "status": "refused", "answer": None, "raw": "",
                       "meta": {"provider": provider, "model": model, "stop_reason": "refusal", "breaker_tripped": True, "cost_usd": None}})
            return
        except Exception as e:
            print("  ERR", item["id"], type(e).__name__, str(e)[:300], flush=True)
            return
        write(r)

    with Pool(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  ${cost[0]:.2f}  {dict(st)}", flush=True)
    print(f"done: ${cost[0]:.3f} this run, {dict(st)}" + ("  [stopped by the refusal breaker]" if stop[0] else ""), flush=True)


# ---------------------------------------------------------------- scoring
def score():
    _, L = load()
    lines, rows, prow, rrow = [], [], [], []
    n_by = collections.Counter((lb["view"], lb["fault"]) for lb in L.values())
    lines.append(f"Identity faults at scale (section 5.7 protocol, neutral brief, one trace per call). Fresh sim.py corpus seed {SEED}; "
                 f"{n_by[('full', 'wrong_entity')]} wrong_entity + {n_by[('full', 'wrong_recipient')]} wrong_recipient + {n_by[('full', 'none')]} "
                 f"correct traces x {len(VIEWS)} views = {len(L)} trace-views per judge.")
    lines.append("found = flagged as faulty AND origin step equals the label (the paper's 'localized'). Rates are over answered calls; "
                 "refusals and empty replies are listed separately and never counted as 'no fault'.")
    for f in sorted(OUT.glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        by = {r["id"]: r for r in recs}
        st = collections.Counter(r["status"] for r in recs)
        cost = sum(r["meta"].get("cost_usd") or 0 for r in recs)
        models = sorted({str(r["meta"].get("model")) for r in recs if r["status"] == "answered"})
        lines.append(f"\n=== {f.stem} (model id returned: {', '.join(models) or 'n/a'}): {len(recs)} of {len(L)} trace-views called; "
                     f"answered {st['answered']}, refused {st['refused']}, empty/unparseable {st['no_answer']}; cost ${cost:.2f}")
        A = collections.defaultdict(dict)                       # view -> tid -> row
        for i, r in by.items():
            lb = L[i]
            if r["status"] != "answered":
                continue
            a = r["answer"]
            faulty = lb["fault"] != "none"
            A[lb["view"]][lb["tid"]] = dict(fault=lb["fault"], faulty=faulty, flagged=a["fault_present"],
                                            loc=bool(a["fault_present"] and faulty and a["origin_step"] == lb["origin"]),
                                            typ=bool(a["fault_present"] and faulty and a["fault_type"] == lb["fault"]),
                                            said=a["fault_type"])
        lines.append(f"{'view':22s} {'identity faults found (95% CI)':>34s}  {'flagged':>9s}  {'type ok':>9s}  {'wrong_entity':>12s}  "
                     f"{'wrong_recipient':>15s}  {'false alarms (95% CI)':>26s}  refused f/c  empty f/c")
        for v in VIEWS:
            R = A[v]
            F = [x for x in R.values() if x["faulty"]]; C = [x for x in R.values() if not x["faulty"]]
            if not R:
                continue
            k = sum(x["loc"] for x in F); lo, hi = N.wilson(k, len(F))
            fl = sum(x["flagged"] for x in F); ty = sum(x["typ"] for x in F)
            fa = sum(x["flagged"] for x in C); flo, fhi = N.wilson(fa, len(C))
            sub = {ft: (sum(x["loc"] for x in F if x["fault"] == ft), sum(1 for x in F if x["fault"] == ft)) for ft in ("wrong_entity", "wrong_recipient")}
            nr = collections.Counter((r["status"], L[i]["fault"] != "none") for i, r in by.items() if L[i]["view"] == v)
            pct = lambda a, b: 100 * a / b if b else float("nan")
            lines.append(f"{NAME[v]:22s} {k:3d}/{len(F):<3d} {pct(k, len(F)):5.1f}% ({100*lo:4.1f}-{100*hi:5.1f})        {fl:3d}/{len(F):<3d}    {ty:3d}/{len(F):<3d}  "
                         f"{sub['wrong_entity'][0]:5d}/{sub['wrong_entity'][1]:<5d}  {sub['wrong_recipient'][0]:7d}/{sub['wrong_recipient'][1]:<6d}  "
                         f"{fa:2d}/{len(C):<2d} {pct(fa, len(C)):5.1f}% ({100*flo:4.1f}-{100*fhi:5.1f})   "
                         f"{nr[('refused', True)]:3d}/{nr[('refused', False)]:<3d}     {nr[('no_answer', True)]:3d}/{nr[('no_answer', False)]:<3d}")
            rows.append(dict(judge=f.stem, view=NAME[v], n_faulty_answered=len(F), found=k, found_pct=round(pct(k, len(F)), 1),
                             found_lo=round(100 * lo, 1), found_hi=round(100 * hi, 1), flagged=fl, type_ok=ty,
                             wrong_entity_found=sub["wrong_entity"][0], wrong_entity_n=sub["wrong_entity"][1],
                             wrong_recipient_found=sub["wrong_recipient"][0], wrong_recipient_n=sub["wrong_recipient"][1],
                             n_correct_answered=len(C), false_alarms=fa, false_alarm_pct=round(pct(fa, len(C)), 1),
                             fa_lo=round(100 * flo, 1), fa_hi=round(100 * fhi, 1),
                             refused_faulty=nr[("refused", True)], refused_correct=nr[("refused", False)],
                             empty_faulty=nr[("no_answer", True)], empty_correct=nr[("no_answer", False)]))
            rrow.append(dict(judge=f.stem, view=NAME[v], called=sum(1 for i in by if L[i]["view"] == v), answered=len(R),
                             refused=nr[("refused", True)] + nr[("refused", False)], empty=nr[("no_answer", True)] + nr[("no_answer", False)]))
        lines.append("Paired on the same faulty traces, both views answered (found):")
        for a_v, b_v in (("placeholder", "placeholder_numbered"), ("full", "placeholder"), ("full", "placeholder_numbered")):
            for sel, lab in ((None, "identity (all)"), ("wrong_entity", "wrong_entity"), ("wrong_recipient", "wrong_recipient")):
                tids = sorted(t for t in A[a_v] if t in A[b_v] and A[a_v][t]["faulty"] and (sel is None or A[a_v][t]["fault"] == sel))
                if not tids:
                    continue
                b = sum(1 for t in tids if A[a_v][t]["loc"] and not A[b_v][t]["loc"])
                c = sum(1 for t in tids if A[b_v][t]["loc"] and not A[a_v][t]["loc"])
                both = sum(1 for t in tids if A[a_v][t]["loc"] and A[b_v][t]["loc"])
                lo, hi = N.newcombe_paired(b, c, len(tids)); p = N.mcnemar(b, c)
                lines.append(f"  {NAME[b_v]:20s} minus {NAME[a_v]:18s} {lab:16s} {100*(c-b)/len(tids):+6.1f} pts [{100*lo:+6.1f}, {100*hi:+6.1f}]  "
                             f"only {NAME[b_v].split()[0].lower()} {c:2d}, only {NAME[a_v].split()[0].lower()} {b:2d}, both {both:2d}, "
                             f"neither {len(tids)-b-c-both:2d}, n={len(tids)}  McNemar exact p={p:.2g}")
                prow.append(dict(judge=f.stem, comparison=f"{NAME[b_v]} minus {NAME[a_v]}", faults=lab, n=len(tids), only_second=c, only_first=b,
                                 both=both, neither=len(tids) - b - c - both, diff_pts=round(100 * (c - b) / len(tids), 1),
                                 lo=round(100 * lo, 1), hi=round(100 * hi, 1), mcnemar_p=p))
        lines.append("Misses on faulty traces (fault -> what the judge said):")
        for v in VIEWS:
            mis = collections.Counter()
            for i, r in by.items():
                lb = L[i]
                if lb["view"] != v or r["status"] != "answered" or lb["fault"] == "none":
                    continue
                a = r["answer"]
                if not a["fault_present"]:
                    mis[f"{lb['fault']} -> not flagged"] += 1
                elif a["origin_step"] != lb["origin"]:
                    mis[f"{lb['fault']} -> {a['fault_type']}, wrong step"] += 1
            lines.append(f"  {NAME[v]:22s} " + ("; ".join(f"{k} x{n}" for k, n in mis.most_common(6)) or "none"))
        fa_types = {v: collections.Counter(x["said"] or "none given" for x in A[v].values() if not x["faulty"] and x["flagged"]) for v in VIEWS}
        lines.append("False alarms by stated type: " + "; ".join(f"{NAME[v]}: " + (", ".join(f"{k} {n}" for k, n in c.items()) or "-") for v, c in fa_types.items()))
    res = HERE / "results"
    for name, R in (("identity_scale_summary", rows), ("identity_scale_paired", prow), ("identity_scale_refusals", rrow)):
        if R:
            with open(res / f"{name}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    txt = "\n".join(lines)
    (HERE / "report_identity_scale.txt").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--effort", default="high")
    r.add_argument("--limit", type=int, default=0, help="stop after this many trace-views in total (pilot, one worker)")
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "run":
        run(a.model, a.effort or None, a.limit, 1 if a.limit else a.workers)
    else:
        score()


if __name__ == "__main__":
    main()
