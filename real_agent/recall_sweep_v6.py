"""External-review item (2026-12-14): how does the derived-token gain depend on detector recall?

Controlled detector: sim.py's detector with its per-mention miss rule for emails, phones and customer ids replaced
by an ENTITY-level rule. A value (kind, lower-cased string) is caught everywhere in the trace iff u < r, where
u = md5("recall_v6|tid|kind|value") / 2**128 is fixed per value. Levels are therefore nested: a value caught at
recall r is caught at every higher r. Names and addresses keep sim.py's rules (unchanged across levels).
The trace is identity_privacy_v5.fixed_trace(t) (the corrected renderer).

Views per level: placeholder_numbered and numbered_derived, built by identity_v4.render() unchanged, with
SIM["detect"] patched. Cohort: held-out 79 identity faults + 79 matched controls (judge GPT-6.1-sol, neutral
brief, same call as every identity judgement). A trace-view whose rendered text is identical to one already in
the set (another level) is judged once and its answer reused.

    python recall_sweep_v6.py build        # judge_set_identity_v6_recall.json + item map (no model calls)
    python recall_sweep_v6.py run [--limit N] [--workers 8]
    python recall_sweep_v6.py report       # identity_v6_recall_report.txt, identity_v6_recall.csv
"""
import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import identity_v4 as V  # noqa: E402
import identity_stress as IS  # noqa: E402
import identity_privacy_v5 as IP  # noqa: E402
import v5_common as K  # noqa: E402
import llm_client  # noqa: E402
from agents import SIM  # noqa: E402

LEVELS = [0.5, 0.6, 0.7, 0.85, 1.0]
VIEWS = ["placeholder_numbered", "numbered_derived"]
SET = HERE / "judge_set_identity_v6_recall.json"
OUT = HERE / "judged_identity_v6" / "recall__openai_gpt-6.1-sol.jsonl"
MODEL = "openai:gpt-6.1-sol"
CAP_USD = 12.0
CONTROLLED = ("EMAIL", "PHONE", "ID")
_orig_detect = SIM["detect"]


def u(tid, kind, val):
    return int(hashlib.md5(f"recall_v6|{tid}|{kind}|{val.lower()}".encode()).hexdigest(), 16) / 2 ** 128


def make_detect(r):
    def detect(trace, kinds):
        lost, caught, n = set(), {k: set() for k in kinds}, [0]

        def visit(v):
            if not isinstance(v, str):
                return v
            n[0] += 1
            for kind in kinds:
                for j, m in enumerate(SIM["RX"][kind].finditer(v)):
                    hit = u(trace["tid"], kind, m.group(0)) < r if kind in CONTROLLED else \
                        not SIM["missed"](f"{trace['tid']}|{n[0]}|{kind}|{j}", SIM["ID_MENTION_MISS"])
                    if hit:
                        caught[kind].add(m.group(0).lower())
                    else:
                        lost.add((n[0], kind, j))
            return v
        SIM["every_string"](trace, visit)
        if kinds and set(kinds) - set(CONTROLLED) - {"NAME", "ADDRESS"}:
            raise ValueError(kinds)
        # values never caught must not be rescued by propagation: drop them from caught (already absent)
        return lost, caught
    return detect


def render(t, view, r):
    SIM["detect"] = make_detect(r)
    try:
        return V.render(IP.fixed_trace(t), view)
    finally:
        SIM["detect"] = _orig_detect


def readable(t, steps):
    """Planted full identifiers (writer + other accounts) of kinds email/phone/cid still readable, and the writer's phone."""
    txt = IP.flat(steps)
    inv = [(k, v, w) for k, v, w in IP.inventory(t) if k in ("email", "phone", "cid")]
    n_read = sum(IP.count(v, txt, k) > 0 for k, v, w in inv)
    wp = t["pii"]["phone"]
    return n_read, len(inv), IP.count(wp, txt, "phone") > 0


def build():
    if SET.exists():
        sys.exit(f"{SET.name} exists; it is not overwritten")
    D = K.Data()
    rng = random.Random(61)
    items, labels, by_text, mapping = [], {}, {}, {}
    for ep in D.F["heldout"] + D.C["heldout"]:
        t = D.T[ep]
        for r in LEVELS:
            for v in VIEWS:
                steps = [f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(render(t, v, r))]
                key = json.dumps(steps)
                if key not in by_text:
                    tid = f"R-{rng.getrandbits(40):010x}"
                    by_text[key] = tid
                    items.append({"id": tid, "view": v, "steps": steps})
                    labels[tid] = {"view": v, "ep": ep, "cohort": "heldout", "fault": t["fault"], "origin": t["origin"]}
                mapping[f"{r}|{v}|{ep}"] = by_text[key]
    rng.shuffle(items)
    SET.write_text(json.dumps({"seed": 61, "levels": LEVELS, "detector": "entity-level recall r for EMAIL/PHONE/ID; sim.py rules otherwise",
                               "items": items, "labels": labels, "map": mapping}))
    print(f"wrote {SET.name}: {len(items)} unique items for {len(mapping)} (level, view, run) cells")


def read(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def run(limit, workers):
    S = json.loads(SET.read_text())
    OUT.parent.mkdir(exist_ok=True)
    done = {r["id"] for r in read(OUT)}
    todo = [x for x in S["items"] if x["id"] not in done]
    if limit:
        todo = todo[:max(0, limit - len(done))]
    provider, model = MODEL.split(":", 1)
    spent0 = sum(r["meta"].get("cost_usd") or 0 for r in read(OUT))
    print(f"{len(done)} done, {len(todo)} to run; spent ${spent0:.2f} (cap ${CAP_USD})")
    lock, cost, stop, unans = threading.Lock(), [spent0], [False], [0]
    from langsmith.utils import ContextThreadPoolExecutor as Pool

    def one(item):
        if stop[0]:
            return
        try:
            r = IS.judge_one(provider, model, item, langsmith_extra={"tags": ["exp10-identity-judge-v6", "recall", item["view"]]})
        except llm_client.RefusalBreaker as e:
            stop[0] = True; print("  STOP:", e); return
        except Exception as e:
            print("  ERR", item["id"], type(e).__name__, str(e)[:150]); return
        with lock:
            with OUT.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            cost[0] += r["meta"]["cost_usd"] or 0
            unans[0] = 0 if r["answered"] else unans[0] + 1
            if unans[0] >= 3:
                stop[0] = True; print("  STOP: three unanswered calls in a row", r["meta"].get("stop_reason"))
            if cost[0] > CAP_USD - 0.3:
                stop[0] = True; print("  STOP: budget")

    with Pool(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}  ${cost[0]:.2f}", flush=True)
    R = read(OUT)
    print(f"done: total ${cost[0]:.2f}; {len(R)} answers, unanswered {sum(not r['answered'] for r in R)}")


def report():
    S = json.loads(SET.read_text())
    D = K.Data()
    ans, n, una, cost = K.answers_from(OUT, {i: i for i in S["labels"]})
    Fc, Cc = D.F["heldout"], D.C["heldout"]
    pf = [e for e in Fc if D.ev[e][0] == "phone_fragment"]
    P = ["Detector-recall sweep (recall_sweep_v6.py). Judge GPT-6.1-sol, neutral brief, corrected renderer.",
         f"{len(S['items'])} unique trace-views judged for {len(S['map'])} cells; calls {n}, unanswered {len(una)} {una[:5]}, cost ${cost:.2f}",
         "Recall r: share of distinct email/phone/customer-id values caught (entity level, nested across r). Names/addresses: sim.py rules.", ""]
    rows = []
    hdr = f"{'r':>5s} {'numb named':>11s} {'deriv named':>12s} {'diff':>32s}  {'pf numb':>8s} {'pf deriv':>9s}  {'FA numb':>8s} {'FA deriv':>9s}  {'readable ids (numb)':>20s} {'writer phone readable':>22s}"
    P.append(hdr)
    for r in LEVELS:
        A = {}
        for v in VIEWS:
            A[v] = {ep: ans[S["map"][f"{r}|{v}|{ep}"]] for ep in Fc + Cc if S["map"][f"{r}|{v}|{ep}"] in ans}
        g = [e for e in Fc if all(e in A[v] for v in VIEWS)]
        pr = K.paired(lambda e: D.named(A["numbered_derived"], e), lambda e: D.named(A["placeholder_numbered"], e), g)
        nn = sum(D.named(A["placeholder_numbered"], e) for e in g); nd = sum(D.named(A["numbered_derived"], e) for e in g)
        pn = sum(D.named(A["placeholder_numbered"], e) for e in pf if e in A["placeholder_numbered"])
        pd = sum(D.named(A["numbered_derived"], e) for e in pf if e in A["numbered_derived"])
        fan = sum(D.flag(A["placeholder_numbered"], e) for e in Cc if e in A["placeholder_numbered"])
        fad = sum(D.flag(A["numbered_derived"], e) for e in Cc if e in A["numbered_derived"])
        rd, tot, wph = 0, 0, 0
        for e in Fc + Cc:
            a, b, w = readable(D.T[e], render(D.T[e], "placeholder_numbered", r)); rd += a; tot += b; wph += w
        P.append(f"{r:5.2f} {nn:>5d}/{len(g):<5d} {nd:>6d}/{len(g):<5d} {K.fmt_paired(pr)[:32]:>32s}  {pn:>4d}/{len(pf):<3d} {pd:>4d}/{len(pf):<4d} "
                 f"{fan:>4d}/{len(Cc):<3d} {fad:>4d}/{len(Cc):<4d} {rd:>8d}/{tot:<5d} {100*rd/tot:5.1f}% {wph:>10d}/{len(Fc)+len(Cc):<4d}")
        P.append(f"      paired: {K.fmt_paired(pr)}")
        rows.append(dict(recall=r, n=len(g), numbered_named=nn, derived_named=nd, diff_pts=round(100 * pr["diff"], 1), lo=round(100 * pr["lo"], 1),
                         hi=round(100 * pr["hi"], 1), p=pr["p"], gained=pr["only_a"], lost=pr["only_b"], pf_n=len(pf), pf_numbered=pn, pf_derived=pd,
                         fa_numbered=fan, fa_derived=fad, readable_ids=rd, ids_total=tot, writer_phone_readable=wph))
    txt = "\n".join(P)
    (HERE / "identity_v6_recall_report.txt").write_text(txt + "\n")
    import csv
    with (HERE / "identity_v6_recall.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build"); sub.add_parser("report")
    rr = sub.add_parser("run"); rr.add_argument("--limit", type=int, default=0); rr.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"build": build, "report": report}[a.cmd]() if a.cmd != "run" else run(a.limit, 1 if a.limit else a.workers)
