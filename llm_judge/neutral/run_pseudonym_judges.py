"""LLM judges on the keyed per-trace pseudonym view, as rendered for storage (not renumbered).

Review objection: no LLM judge ever saw a keyed-pseudonym view; the probe's pseudonym = numbered equivalence comes from
sim.py's renumber(). Here the same 150 traces as run_identity_scale.py (50 wrong_entity + 50 wrong_recipient + 50
correct, corpus seed 20261112) are rendered with sim.py's render(t, "pseudo_trace"): hash-like tokens such as
<EMAIL_3fa2c1d0>, keyed HMAC with one key per trace, exactly what the view stores. Same three judges, same neutral
brief (SPEC_neutral.md), same schema, one trace per call, same effort and call path (run_identity_scale.judge_one).

    python run_pseudonym_judges.py build
    python run_pseudonym_judges.py run --model openai:gpt-6.1-sol --limit 20      # pilot, one worker
    python run_pseudonym_judges.py run --model openai:gpt-6.1-sol
    python run_pseudonym_judges.py score
Scoring reads the full / typed / numbered answers of answers_identity_scale/ (read-only) and the new pseudonym answers.
Two definitions of "found" are reported side by side:
  identity-named : flagged, fault_type is an identity type (wrong_entity or wrong_recipient), origin step exact
  right step     : flagged and origin step exact, any fault_type (the definition of report_identity_scale.txt)
plus exact-type (fault_type equals the label and step exact).
A refusal or an empty / unparseable reply is stored as such and never scored as "no fault".
Outputs: answers_pseudonym_judges/{inputs.json,labels.json,<model>.jsonl}, results/pseudonym_judges_*.csv,
         report_pseudonym_judges.txt. Nothing in answers_identity_scale/ is written.
"""
import argparse
import collections
import contextlib
import csv
import io
import json
import pathlib
import random
import re
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_neutral as N  # noqa: E402
import run_identity_scale as I  # noqa: E402  (judge_one, corpus seed; its files are only read)
import llm_client  # noqa: E402

SEED = 20261113                      # item ids and call order of this run; the corpus seed stays I.SEED
OUT = HERE / "answers_pseudonym_judges"
VIEW = "pseudo_trace"
EXPERIMENT = "pseudonym-judges-5.7"
VIEWS = ["full", "placeholder", "placeholder_numbered", VIEW]
NAME = {"full": "Full", "placeholder": "Typed placeholder", "placeholder_numbered": "Numbered placeholder",
        VIEW: "Per-trace pseudonym"}
IDENTITY = ("wrong_entity", "wrong_recipient")
HASH_TOKEN = re.compile(r"<[A-Z]+_[0-9a-f]{8}>")


def build():
    import matplotlib
    matplotlib.use("Agg")
    src = (HERE.parent.parent / "sim.py").read_text()
    S = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src[:src.index("# %% [markdown]\n# ## 3. Privacy metrics")], S)
        new, _ = S["make_corpus"](seed=I.SEED, n=4000)
    by_tid = {t["tid"]: t for t in new}
    old_items, old_labels = I.load()
    olds = {i["id"]: i for i in old_items}
    fmt = lambda t, v: [f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(S["render"](t, v))]
    # the regenerated corpus must reproduce, byte for byte, what the judges saw in the identity-scale run
    n_chk = 0
    for rid, lb in old_labels.items():
        t = by_tid[lb["tid"]]
        assert (t["fault"], t["origin"], t["uid"]) == (lb["fault"], lb["origin"], lb["uid"]), rid
        assert fmt(t, lb["view"]) == olds[rid]["steps"], f"render mismatch {rid}"
        n_chk += 1
    sample = [by_tid[lb["tid"]] for lb in old_labels.values() if lb["view"] == "full"]
    rnd = random.Random(SEED)
    items, labels = [], {}
    n_tok = 0
    for t in sample:
        rid = "P-" + "".join(rnd.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))
        steps = fmt(t, VIEW)
        n_tok += len(HASH_TOKEN.findall("\n".join(steps)))
        assert not re.search(r"<[A-Z]+_\d{1,7}>", "\n".join(steps))   # no numbered token (an 8-hex hash can be all digits)
        labels[rid] = dict(view=VIEW, tid=t["tid"], uid=t["uid"], fault=t["fault"], origin=t["origin"], task=t["task"],
                           family=S["FAMILY"].get(t["fault"], "none"))
        items.append(dict(id=rid, view=VIEW, steps=steps))
    rnd.shuffle(items)
    OUT.mkdir(exist_ok=True)
    for name, obj in (("inputs.json", items), ("labels.json", labels)):
        f = OUT / name
        if f.exists():
            raise SystemExit(f"{f} exists; not overwriting")
        f.write_text(json.dumps(obj))
    print(f"checked {n_chk} stored identity-scale trace-views against the regenerated corpus: identical")
    print(f"{len(items)} pseudonym trace-views, {dict(collections.Counter(l['fault'] for l in labels.values()))}, "
          f"{n_tok} hash tokens ({n_tok / len(items):.1f} per trace)")
    print("example:\n" + "\n".join(items[0]["steps"])[:1400])


def load():
    return json.loads((OUT / "inputs.json").read_text()), json.loads((OUT / "labels.json").read_text())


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
            r = I.judge_one(provider, model, effort, item, langsmith_extra={
                "tags": [EXPERIMENT, N.tag_of(model_spec), item["view"]], "metadata": {"view": item["view"], "experiment": EXPERIMENT}})
        except llm_client.RefusalBreaker as e:
            first = not stop[0]
            stop[0] = True
            print("  STOP:", e, flush=True)
            if first and "in a row; stopping" in str(e):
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
METRICS = [("named", "identity-named + exact step"), ("loc", "flagged at right step"), ("typ", "exact type + exact step")]


def score():
    _, Lp = load()
    _, Lo = I.load()
    L = {**Lo, **Lp}
    lines, rows, prow, rrow = [], [], [], []
    nf = sum(1 for l in Lp.values() if l["fault"] != "none"); nc = len(Lp) - nf
    lines += [
        f"LLM judges on the keyed per-trace pseudonym view as stored (tokens like <EMAIL_3fa2c1d0>, NOT renumbered). Neutral brief "
        f"(SPEC_neutral.md), one trace per call, effort high. Same {len(Lp)} traces as report_identity_scale.txt (corpus seed {I.SEED}): "
        f"{nf} identity faults (50 wrong_entity + 50 wrong_recipient) + {nc} correct.",
        "Full / typed / numbered rows are re-scored from answers_identity_scale/ (run 2026-11-12, not re-called); the pseudonym row is new.",
        "Definitions of 'found' on a faulty trace:",
        "  identity-named : flagged AND fault_type in {wrong_entity, wrong_recipient} AND origin step equals the label",
        "  right step     : flagged AND origin step equals the label, any fault_type (definition used in report_identity_scale.txt)",
        "  exact type     : flagged AND fault_type equals the label AND origin step equals the label",
        "Rates are over answered calls; refusals and empty replies are listed separately and never counted as 'no fault'. "
        "95% CIs are Wilson intervals; paired tests are exact McNemar on the same traces."]
    for f in sorted(OUT.glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        old_f = I.OUT / f.name
        old = [json.loads(l) for l in old_f.read_text().splitlines() if l.strip()] if old_f.exists() else []
        by = {r["id"]: r for r in old + recs}
        st = collections.Counter(r["status"] for r in recs)
        cost = sum(r["meta"].get("cost_usd") or 0 for r in recs)
        models = sorted({str(r["meta"].get("model")) for r in recs if r["status"] == "answered"})
        lines.append(f"\n=== {f.stem} (model id returned: {', '.join(models) or 'n/a'}): pseudonym view {len(recs)} of {len(Lp)} called; "
                     f"answered {st['answered']}, refused {st['refused']}, empty/unparseable {st['no_answer']}; cost of the new calls ${cost:.2f}")
        A = collections.defaultdict(dict)
        for i, r in by.items():
            lb = L[i]
            if r["status"] != "answered":
                continue
            a = r["answer"]
            faulty = lb["fault"] != "none"
            step_ok = bool(a["fault_present"] and faulty and a["origin_step"] == lb["origin"])
            A[lb["view"]][lb["tid"]] = dict(fault=lb["fault"], faulty=faulty, flagged=a["fault_present"], loc=step_ok,
                                            named=bool(step_ok and a["fault_type"] in IDENTITY),
                                            typ=bool(step_ok and a["fault_type"] == lb["fault"]), said=a["fault_type"])
        lines.append(f"{'view':22s} {'identity-named+step (95% CI)':>32s}  {'right step (95% CI)':>30s}  {'exact type':>10s}  {'flagged':>8s}  "
                     f"{'w_entity':>8s}  {'w_recip':>8s}  {'false alarms (95% CI)':>26s}  refused f/c  empty f/c")
        pct = lambda a, b: 100 * a / b if b else float("nan")
        for v in VIEWS:
            R = A[v]
            if not R:
                continue
            F = [x for x in R.values() if x["faulty"]]; C = [x for x in R.values() if not x["faulty"]]
            k = sum(x["named"] for x in F); lo, hi = N.wilson(k, len(F))
            k2 = sum(x["loc"] for x in F); lo2, hi2 = N.wilson(k2, len(F))
            ty = sum(x["typ"] for x in F); fl = sum(x["flagged"] for x in F)
            fa = sum(x["flagged"] for x in C); flo, fhi = N.wilson(fa, len(C))
            sub = {ft: (sum(x["named"] for x in F if x["fault"] == ft), sum(1 for x in F if x["fault"] == ft)) for ft in IDENTITY}
            nr = collections.Counter((r["status"], L[i]["fault"] != "none") for i, r in by.items() if L[i]["view"] == v)
            lines.append(f"{NAME[v]:22s} {k:3d}/{len(F):<3d} {pct(k, len(F)):5.1f}% ({100*lo:4.1f}-{100*hi:5.1f})        "
                         f"{k2:3d}/{len(F):<3d} {pct(k2, len(F)):5.1f}% ({100*lo2:4.1f}-{100*hi2:5.1f})     {ty:3d}/{len(F):<3d}   {fl:3d}/{len(F):<3d}  "
                         f"{sub['wrong_entity'][0]:4d}/{sub['wrong_entity'][1]:<3d}  {sub['wrong_recipient'][0]:4d}/{sub['wrong_recipient'][1]:<3d}  "
                         f"{fa:2d}/{len(C):<2d} {pct(fa, len(C)):5.1f}% ({100*flo:4.1f}-{100*fhi:5.1f})   "
                         f"{nr[('refused', True)]:3d}/{nr[('refused', False)]:<3d}     {nr[('no_answer', True)]:3d}/{nr[('no_answer', False)]:<3d}")
            rows.append(dict(judge=f.stem, view=NAME[v], n_faulty_answered=len(F),
                             found_identity_named=k, found_identity_named_pct=round(pct(k, len(F)), 1), named_lo=round(100 * lo, 1), named_hi=round(100 * hi, 1),
                             found_right_step=k2, found_right_step_pct=round(pct(k2, len(F)), 1), step_lo=round(100 * lo2, 1), step_hi=round(100 * hi2, 1),
                             found_exact_type=ty, flagged=fl,
                             wrong_entity_named=sub["wrong_entity"][0], wrong_entity_n=sub["wrong_entity"][1],
                             wrong_recipient_named=sub["wrong_recipient"][0], wrong_recipient_n=sub["wrong_recipient"][1],
                             n_correct_answered=len(C), false_alarms=fa, false_alarm_pct=round(pct(fa, len(C)), 1),
                             fa_lo=round(100 * flo, 1), fa_hi=round(100 * fhi, 1),
                             refused_faulty=nr[("refused", True)], refused_correct=nr[("refused", False)],
                             empty_faulty=nr[("no_answer", True)], empty_correct=nr[("no_answer", False)]))
            rrow.append(dict(judge=f.stem, view=NAME[v], called=sum(1 for i in by if L[i]["view"] == v), answered=len(R),
                             refused=nr[("refused", True)] + nr[("refused", False)], empty=nr[("no_answer", True)] + nr[("no_answer", False)]))
        lines.append("Paired on the same faulty traces, both views answered (second view minus first):")
        for a_v, b_v in ((VIEW, "placeholder_numbered"), (VIEW, "full"), (VIEW, "placeholder")):
            for key, mlab in METRICS[:2]:
                for sel, lab in ((None, "identity (all)"), ("wrong_entity", "wrong_entity"), ("wrong_recipient", "wrong_recipient")):
                    tids = sorted(t for t in A[a_v] if t in A[b_v] and A[a_v][t]["faulty"] and (sel is None or A[a_v][t]["fault"] == sel))
                    if not tids:
                        continue
                    b = sum(1 for t in tids if A[a_v][t][key] and not A[b_v][t][key])
                    c = sum(1 for t in tids if A[b_v][t][key] and not A[a_v][t][key])
                    both = sum(1 for t in tids if A[a_v][t][key] and A[b_v][t][key])
                    lo, hi = N.newcombe_paired(b, c, len(tids)); p = N.mcnemar(b, c)
                    if sel is None or key == "named":
                        lines.append(f"  {NAME[b_v]:20s} minus {NAME[a_v]:19s} [{mlab:27s}] {lab:16s} {100*(c-b)/len(tids):+6.1f} pts [{100*lo:+6.1f}, {100*hi:+6.1f}]  "
                                     f"only {NAME[b_v].split()[0].lower()} {c:2d}, only pseudonym {b:2d}, both {both:3d}, "
                                     f"neither {len(tids)-b-c-both:2d}, n={len(tids)}  McNemar exact p={p:.2g}")
                    prow.append(dict(judge=f.stem, comparison=f"{NAME[b_v]} minus {NAME[a_v]}", metric=mlab, faults=lab, n=len(tids), only_second=c,
                                     only_pseudonym=b, both=both, neither=len(tids) - b - c - both, diff_pts=round(100 * (c - b) / len(tids), 1),
                                     lo=round(100 * lo, 1), hi=round(100 * hi, 1), mcnemar_p=p))
        # false alarms paired, correct traces
        for b_v in ("placeholder_numbered", "full"):
            tids = sorted(t for t in A[VIEW] if t in A[b_v] and not A[VIEW][t]["faulty"])
            b = sum(1 for t in tids if A[VIEW][t]["flagged"] and not A[b_v][t]["flagged"])
            c = sum(1 for t in tids if A[b_v][t]["flagged"] and not A[VIEW][t]["flagged"])
            lines.append(f"  false alarms on the {len(tids)} correct traces, pseudonym vs {NAME[b_v]}: only pseudonym {b}, only {NAME[b_v].split()[0].lower()} {c}, "
                         f"McNemar exact p={N.mcnemar(b, c):.2g}")
        lines.append("Misses on faulty traces under the identity-named definition (fault -> what the judge said):")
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
                elif a["fault_type"] not in IDENTITY:
                    mis[f"{lb['fault']} -> {a['fault_type']}, right step"] += 1
            lines.append(f"  {NAME[v]:22s} " + ("; ".join(f"{k} x{n}" for k, n in mis.most_common(6)) or "none"))
        swaps = {v: sum(1 for x in A[v].values() if x["faulty"] and x["named"] and not x["typ"]) for v in VIEWS}
        lines.append("Identity-named with the other identity type (counted as found under identity-named, not under exact type): "
                     + "; ".join(f"{NAME[v]} {n}" for v, n in swaps.items()))
        fa_types = {v: collections.Counter(x["said"] or "none given" for x in A[v].values() if not x["faulty"] and x["flagged"]) for v in VIEWS}
        lines.append("False alarms by stated type: " + "; ".join(f"{NAME[v]}: " + (", ".join(f"{k} {n}" for k, n in c.items()) or "-") for v, c in fa_types.items()))
    res = HERE / "results"
    for name, R in (("pseudonym_judges_summary", rows), ("pseudonym_judges_paired", prow), ("pseudonym_judges_refusals", rrow)):
        if R:
            with open(res / f"{name}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    txt = "\n".join(lines)
    (HERE / "report_pseudonym_judges.txt").write_text(txt + "\n")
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
