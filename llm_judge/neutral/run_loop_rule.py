"""Does the bounded-retry rule sentence suppress detection of real loops?

Follow-up to real_agent/judge_rule_brief.py. Synthetic loop faults (sim.py: a call repeated 2-4 more times, then the trace
ends without acting, escalating or mailing) and an equal number of correct traces are judged by GPT-6.1-sol, one trace
per call, under both briefs: SPEC_neutral.md (original) and real_agent/SPEC_neutral_retry_rule.md (rule), in the full,
field_hash and metadata_only views.

Traces: the 10 loop traces of the 5.7 sample + 10 of its 20 correct traces (seed 20261113 pick), with their existing
trace-view ids; plus 20 loop + 20 correct traces from the seed-20261112 corpus, one per user, no user/id/name/email in
common with the 90 judged traces or the identity-scale sample. Original-brief answers for the 5.7 trace-views are reused
from answers/openai_gpt-6.1-sol.jsonl (run 2026-11-09); everything else is a new call.

    python run_loop_rule.py build
    python run_loop_rule.py run --brief rule [--limit 10]
    python run_loop_rule.py run --brief orig
    python run_loop_rule.py score
Outputs: answers_loop_rule/{inputs,labels}.json, <model>__{orig,rule}.jsonl, results/loop_rule.csv, report_loop_rule.txt.
"""
import argparse, collections, contextlib, csv, io, json, pathlib, random, sys, threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_neutral as N  # noqa: E402
import run_identity_scale as I  # noqa: E402
import llm_client  # noqa: E402
from llm_client import complete, cost_usd, traceable  # noqa: E402

OUT = HERE / "answers_loop_rule"
VIEWS = ["full", "field_hash", "metadata_only"]
SPECS = {"orig": N.SPEC, "rule": (HERE.parent.parent / "real_agent" / "SPEC_neutral_retry_rule.md").read_text()}
MODEL = "openai:gpt-6.1-sol"
SEED = 20261113
BUDGET = 1.40
EXPERIMENT = "loop-rule-brief"


def build():
    import matplotlib
    matplotlib.use("Agg")
    rnd = random.Random(SEED)
    items, labels = [], {}
    # ---- 5.7 sample: existing ids
    by_tid = collections.defaultdict(dict)
    for rid, L in N.LABELS.items():
        by_tid[L["tid"]][L["view"]] = rid
    fault = {L["tid"]: L["fault"] for L in N.LABELS.values()}
    loops = sorted(t for t, f in fault.items() if f == "loop")
    good = rnd.sample(sorted(t for t, f in fault.items() if f == "none"), len(loops))
    old_items = {t["id"]: (v, t) for v, t in N.traces()}
    for tid in loops + good:
        for v in VIEWS:
            rid = by_tid[tid][v]; L = N.LABELS[rid]
            labels[rid] = dict(view=v, tid=tid, fault=L["fault"], origin=L["origin"], source="5.7 sample (seed 7)", key=f"s7-{tid}")
            items.append(dict(id=rid, view=v, steps=old_items[rid][1]["steps"]))
    # ---- extra traces from the seed-20261112 corpus
    src = (HERE.parent.parent / "sim.py").read_text()
    S = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src[:src.index("# %% [markdown]\n# ## 3. Privacy metrics")], S)
        old = S["corpus"]
        new, _ = S["make_corpus"](seed=I.SEED, n=4000)
    KEYS = ("name", "email", "cid", "related_cid", "wrong_cid", "wrong_email")
    ban = set()
    for t in {L["tid"] for L in N.LABELS.values()}:
        ban |= {str(old[t]["pii"][k]).lower() for k in KEYS if old[t]["pii"].get(k)}
    ban_uid_old = {old[L["tid"]]["uid"] for L in N.LABELS.values()}
    id_tids = {L["tid"] for L in json.loads((I.OUT / "labels.json").read_text()).values()}
    ban_uid_new = {new[t]["uid"] for t in id_tids}
    for t in id_tids:
        ban |= {str(new[t]["pii"][k]).lower() for k in KEYS if new[t]["pii"].get(k)}
    pool = [t for t in new if t["uid"] not in ban_uid_old and t["uid"] not in ban_uid_new
            and not ({str(t["pii"][k]).lower() for k in KEYS if t["pii"].get(k)} & ban)]
    rnd.shuffle(pool)
    need, used, extra = {"loop": 20, "none": 20}, set(), []
    for t in pool:
        if need.get(t["fault"], 0) > 0 and t["uid"] not in used:
            extra.append(t); used.add(t["uid"]); need[t["fault"]] -= 1
    assert not any(need.values())
    for t in extra:
        for v in VIEWS:
            rid = "L-" + "".join(rnd.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))
            labels[rid] = dict(view=v, tid=t["tid"], fault=t["fault"], origin=t["origin"], source=f"seed {I.SEED} corpus", key=f"n-{t['tid']}")
            items.append(dict(id=rid, view=v, steps=[f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(S["render"](t, v))]))
    rnd.shuffle(items)
    OUT.mkdir(exist_ok=True)
    for name, obj in (("inputs.json", items), ("labels.json", labels)):
        assert not (OUT / name).exists(), "not overwriting"
        (OUT / name).write_text(json.dumps(obj))
    print(len(items), "trace-views;", dict(collections.Counter((L["source"], L["fault"]) for L in labels.values() if L["view"] == "full")))


def load():
    return json.loads((OUT / "inputs.json").read_text()), json.loads((OUT / "labels.json").read_text())


def spent():
    return sum((json.loads(l)["meta"].get("cost_usd") or 0) for f in OUT.glob("*.jsonl") for l in f.read_text().splitlines() if l.strip())


def run(brief, limit, workers):
    provider, model = MODEL.split(":", 1)
    items, L = load()
    out = OUT / f"{N.tag_of(MODEL)}__{brief}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [x for x in items if x["id"] not in done and not (brief == "orig" and L[x["id"]]["source"].startswith("5.7"))]
    if limit:
        todo = todo[:max(0, limit - len(done))]
    print(f"{brief}: {len(done)} done, {len(todo)} to run; spent so far ${spent():.2f}", flush=True)
    lock, cost, stop = threading.Lock(), [spent()], [False]

    @traceable(run_type="chain", name="judge_loop_rule")
    def judge_one(item):
        text, meta = complete(provider, model, SPECS[brief], "Trace:\n" + "\n".join(item["steps"]), effort="high", max_tokens=16000,
                              schema=N.SCHEMA, cache_system=True)
        meta["cost_usd"] = cost_usd(meta)
        a, status = None, "answered"
        if meta.get("stop_reason") == "refusal":
            status = "refused"
        else:
            try:
                a = json.loads(text); assert isinstance(a.get("fault_present"), bool)
            except Exception:
                a, status = None, "no_answer"
        ans = None
        if a is not None:
            ans = {"id": item["id"], "fault_present": a["fault_present"],
                   "fault_type": None if a.get("fault_type") in (None, "none") else a.get("fault_type"),
                   "origin_step": None if a.get("origin_step") is None or a.get("origin_step") < 0 else a.get("origin_step")}
            meta["reasoning"] = a.get("reasoning", "")
        return {"id": item["id"], "view": item["view"], "brief": brief, "status": status, "answer": ans, "raw": text, "meta": meta}

    def one(item):
        if stop[0]:
            return
        if cost[0] >= BUDGET:
            stop[0] = True; print("  STOP: budget", flush=True); return
        try:
            r = judge_one(item, langsmith_extra={"tags": [EXPERIMENT, brief, item["view"]]})
        except llm_client.RefusalBreaker as e:
            stop[0] = True; print("  STOP:", e, flush=True); return
        except Exception as e:
            print("  ERR", item["id"], type(e).__name__, str(e)[:200], flush=True); return
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            cost[0] += r["meta"].get("cost_usd") or 0

    from langsmith.utils import ContextThreadPoolExecutor as Pool
    with Pool(max_workers=workers) as ex:
        list(ex.map(one, todo))
    print(f"done; total spent ${spent():.3f}", flush=True)


def score():
    _, L = load()
    tag = N.tag_of(MODEL)
    A = {"orig": {}, "rule": {}}; status = {"orig": collections.Counter(), "rule": collections.Counter()}; cost = {}
    for brief in A:
        f = OUT / f"{tag}__{brief}.jsonl"
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
        cost[brief] = sum(r["meta"].get("cost_usd") or 0 for r in recs)
        for r in recs:
            status[brief][r["status"]] += 1
            if r["status"] == "answered":
                A[brief][r["id"]] = r["answer"]
    reused = 0
    for l in (HERE / "answers" / f"{tag}.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r["answer"]["id"] in L and r["meta"].get("stop_reason") != "refusal":
                A["orig"][r["answer"]["id"]] = r["answer"]; reused += 1
    nl = sum(1 for x in L.values() if x["view"] == "full" and x["fault"] == "loop"); nc = sum(1 for x in L.values() if x["view"] == "full" and x["fault"] == "none")
    lines = [f"Loop detection under the two briefs, judge {MODEL}, one trace per call. {nl} synthetic loop traces + {nc} correct traces x {len(VIEWS)} views.",
             "Sources (full view): " + str(dict(collections.Counter((x["source"], x["fault"]) for x in L.values() if x["view"] == "full"))),
             f"original brief = SPEC_neutral.md: {status['orig']['answered']} new calls answered (refused {status['orig']['refused']}, empty "
             f"{status['orig']['no_answer']}, ${cost['orig']:.2f}) + {reused} answers reused from answers/{tag}.jsonl for the 5.7 trace-views.",
             f"rule brief = real_agent/SPEC_neutral_retry_rule.md: {status['rule']['answered']} calls answered (refused {status['rule']['refused']}, "
             f"empty {status['rule']['no_answer']}, ${cost['rule']:.2f}). Total new spend ${cost['orig'] + cost['rule']:.2f}.",
             "localized = flagged AND origin step equals the label; flagged = fault_present true; false alarm = flagged on a correct trace.", ""]
    pct = lambda a, b: 100 * a / b if b else float("nan")
    rows = []
    def cell(k, n):
        lo, hi = N.wilson(k, n)
        return f"{k:2d}/{n:<2d} {pct(k, n):5.1f}% ({100*lo:4.1f}-{100*hi:5.1f})"
    for metric, sel, fn in (("loops localized", "loop", lambda a, lb: bool(a["fault_present"] and a["origin_step"] == lb["origin"])),
                            ("loops flagged (any step)", "loop", lambda a, lb: bool(a["fault_present"])),
                            ("loops flagged with type 'loop'", "loop", lambda a, lb: bool(a["fault_present"] and a["fault_type"] == "loop")),
                            ("false alarms on correct traces", "none", lambda a, lb: bool(a["fault_present"]))):
        lines.append(f"{metric}")
        lines.append(f"  {'view':14s} {'original brief':>26s}   {'rule brief':>26s}   paired rule vs original (same traces)")
        for v in VIEWS:
            ids = [i for i, lb in L.items() if lb["view"] == v and lb["fault"] == sel]
            x = {b: {i: fn(A[b][i], L[i]) for i in ids if i in A[b]} for b in A}
            both = [i for i in ids if i in x["orig"] and i in x["rule"]]
            b_ = sum(1 for i in both if x["orig"][i] and not x["rule"][i]); c_ = sum(1 for i in both if x["rule"][i] and not x["orig"][i])
            k0, n0, k1, n1 = sum(x["orig"].values()), len(x["orig"]), sum(x["rule"].values()), len(x["rule"])
            lines.append(f"  {v:14s} {cell(k0, n0)}   {cell(k1, n1)}   {pct(c_ - b_, len(both)):+6.1f} pts; only original {b_}, only rule {c_}, "
                         f"n={len(both)}, McNemar exact p={N.mcnemar(b_, c_):.2g}")
            l0, h0 = N.wilson(k0, n0); l1, h1 = N.wilson(k1, n1)
            rows.append(dict(metric=metric, view=v, orig_k=k0, orig_n=n0, orig_pct=round(pct(k0, n0), 1), orig_lo=round(100 * l0, 1), orig_hi=round(100 * h0, 1),
                             rule_k=k1, rule_n=n1, rule_pct=round(pct(k1, n1), 1), rule_lo=round(100 * l1, 1), rule_hi=round(100 * h1, 1),
                             only_orig=b_, only_rule=c_, n_paired=len(both), mcnemar_p=N.mcnemar(b_, c_)))
        lines.append("")
    lines.append("What the judge said on loop traces it did not localize (brief, view):")
    for b in ("orig", "rule"):
        for v in VIEWS:
            c = collections.Counter()
            for i, lb in L.items():
                if lb["view"] == v and lb["fault"] == "loop" and i in A[b]:
                    a = A[b][i]
                    if not a["fault_present"]: c["not flagged"] += 1
                    elif a["origin_step"] != lb["origin"]: c[f"{a['fault_type']} at step {a['origin_step']} (label {lb['origin']})"] += 1
            lines.append(f"  {b:5s} {v:14s} " + ("; ".join(f"{k} x{n}" for k, n in c.most_common(6)) or "none"))
    reps = collections.Counter()
    lines.append("By source, loops localized (original / rule): " + "; ".join(
        f"{src} {v}: " + "/".join(f"{sum(1 for i, lb in L.items() if lb['view'] == v and lb['fault'] == 'loop' and lb['source'] == src and i in A[b] and A[b][i]['fault_present'] and A[b][i]['origin_step'] == lb['origin'])}"
                                  for b in ("orig", "rule")) + f" of {sum(1 for lb in L.values() if lb['view'] == v and lb['fault'] == 'loop' and lb['source'] == src)}"
        for src in sorted({lb["source"] for lb in L.values()}) for v in VIEWS))
    with open(HERE / "results" / "loop_rule.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    txt = "\n".join(lines)
    (HERE / "report_loop_rule.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build"); sub.add_parser("score")
    r = sub.add_parser("run"); r.add_argument("--brief", required=True, choices=["orig", "rule"]); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"build": build, "score": score}.get(a.cmd, lambda: run(a.brief, a.limit, 1 if a.limit else a.workers))()
