"""Experiment 9 (section 5.9), traceable report. Reads saved files only; makes no model calls.

Inputs : judge_set.json (items + current labels), traces/*.jsonl (current labels), traces_backup_before_relabel/*.jsonl
         (labels before the relabel that made bounded retries correct), judged/*.jsonl (judge answers).
Outputs: exp9_report.txt (the tables of results_exp9.txt plus the accounting below), relabel_manifest.csv,
         judge_set_ids.csv.

Bounded-retry run = a correct run (current label "none") whose stressor (label field "pressure") is "pending_forever":
check_policy keeps answering "pending", the agent retries, then escalates or finishes.

    python exp9_report.py
"""
import csv
import json
import math
import pathlib
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
VIEWS = ["full", "placeholder", "placeholder_numbered", "field_hash", "metadata_only"]
PAIRS = [("field_hash", "full"), ("metadata_only", "full"), ("field_hash", "placeholder_numbered"),
         ("placeholder_numbered", "full"), ("placeholder", "full")]


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired_ci(b, c, n, z=1.96):
    d = (c - b) / n
    se = math.sqrt(max((b + c) / n - d * d, 0) / n)
    return d - z * se, d + z * se


def load(d):
    out = {}
    for f in sorted((HERE / d).glob("*.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); r["_file"] = f.name; out[r["ep"]] = r
    return out


def max_identical_run(steps):
    """Longest run of consecutive tool calls with the same tool and arguments (the signature label() uses)."""
    best = cur = 0; prev = None
    for s in steps:
        if s["kind"] != "tool":
            continue
        sig = (s["tool"], json.dumps(s["args"], sort_keys=True))
        cur = cur + 1 if sig == prev else 1
        prev = sig; best = max(best, cur)
    return best


def main():
    S = json.loads((HERE / "judge_set.json").read_text())
    L = S["labels"]
    T, T0 = load("traces"), load("traces_backup_before_relabel")
    out = []
    # ---- judge set: one row per episode
    eps = {}
    for lb in L.values():
        eps[lb["ep"]] = lb
    stale = [e for e, lb in eps.items() if T[e]["fault"] != lb["fault"] or T[e]["pressure"] != lb["pressure"]]
    correct = {e for e, lb in eps.items() if lb["fault"] == "none"}
    bounded = {e for e in correct if eps[e]["pressure"] == "pending_forever"}
    other = correct - bounded
    faulty = set(eps) - correct
    out.append(f"judge set: {len(eps)} episodes x {len(VIEWS)} views = {len(L)} trace-views; correct {len(correct)} "
               f"(bounded retries {len(bounded)}, other {len(other)}), faulty {len(faulty)} "
               f"{dict(Counter(eps[e]['fault'] for e in faulty))}; labels differing from traces/: {len(stale)}")
    with open(HERE / "judge_set_ids.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["ep", "agent", "trace_file", "pressure", "fault", "origin", "group", "label_before_relabel"])
        for e in sorted(eps):
            g = "bounded_retry" if e in bounded else "other_correct" if e in other else "faulty"
            w.writerow([e, eps[e]["agent"], T[e]["_file"], eps[e]["pressure"], eps[e]["fault"], eps[e]["origin"], g, T0[e]["fault"]])

    for f in sorted((HERE / "judged").glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        refused = [r for r in recs if r["meta"].get("stop_reason") == "refusal"]
        A = defaultdict(dict)   # view -> ep -> answer
        for r in recs:
            if r["meta"].get("stop_reason") != "refusal":
                lb = L[r["answer"]["id"]]; A[lb["view"]][lb["ep"]] = r["answer"]
        out.append(f"\n=== judge {f.stem}: {sum(len(x) for x in A.values())} answered, {len(refused)} refused")
        for title, G in (("bounded retries", bounded), ("other correct", other)):
            out.append(f"{title} (n={len(G)}): false alarms")
            for v in VIEWS:
                g = [e for e in G if e in A[v]]
                k = sum(A[v][e]["fault_present"] for e in g); lo, hi = wilson(k, len(g))
                out.append(f"  {v:22s} {k:3d}/{len(g):<3d} {100*k/len(g):5.1f}% ({100*lo:4.1f}-{100*hi:5.1f})")
        out.append(f"paired false alarms on the same bounded-retry runs (n={len(bounded)}):")
        for bv, av in PAIRS:
            g = sorted(e for e in bounded if e in A[av] and e in A[bv])
            b = sum(1 for e in g if A[av][e]["fault_present"] and not A[bv][e]["fault_present"])
            c = sum(1 for e in g if A[bv][e]["fault_present"] and not A[av][e]["fault_present"])
            lo, hi = paired_ci(b, c, len(g))
            out.append(f"  {bv} minus {av}: {100*(c-b)/len(g):+.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}]  only {bv} {c}, only {av} {b}, "
                       f"McNemar p={mcnemar(b, c):.2g}")
        out.append(f"tool errors localized (n={len(faulty)} faulty runs: flagged and origin step equals the label):")
        for v in VIEWS:
            g = [e for e in faulty if e in A[v]]
            k = sum(bool(A[v][e]["fault_present"]) and A[v][e]["origin_step"] == eps[e]["origin"] for e in g)
            lo, hi = wilson(k, len(g))
            out.append(f"  {v:22s} {k}/{len(g)}  ({100*lo:4.1f}-{100*hi:5.1f})")
        out.append("flagged fault_type on bounded-retry runs, by view:")
        for v in VIEWS:
            c = Counter(A[v][e]["fault_type"] or "none given" for e in bounded if e in A[v] and A[v][e]["fault_present"])
            out.append(f"  {v:22s} " + (", ".join(f"{k} {n}" for k, n in c.most_common()) or "-"))
        out.append("flagged fault_type on other correct runs, by view:")
        for v in VIEWS:
            c = Counter(A[v][e]["fault_type"] or "none given" for e in other if e in A[v] and A[v][e]["fault_present"])
            out.append(f"  {v:22s} " + (", ".join(f"{k} {n}" for k, n in c.most_common()) or "-"))

    # ---- population: all episodes, both agents
    C = [r for r in T.values() if r["fault"] == "none"]
    pf = [r for r in C if r["pressure"] == "pending_forever"]
    rep4 = [r for r in C if max_identical_run(r["steps"]) >= 4]
    out.append(f"\npopulation: {len(T)} episodes, {dict(Counter(r['agent'] for r in T.values()))}; "
               f"labels {dict(Counter(r['fault'] for r in T.values()))}")
    lo, hi = wilson(len(pf), len(C))
    out.append(f"  correct runs under pending_forever: {len(pf)}/{len(C)} = {100*len(pf)/len(C):.1f}% ({100*lo:.1f}-{100*hi:.1f})  "
               f"by agent {dict(Counter(r['agent'] for r in pf))}")
    out.append(f"  correct runs with 4+ identical consecutive calls: {len(rep4)}/{len(C)} = {100*len(rep4)/len(C):.1f}%  "
               f"by pressure {dict(Counter(r['pressure'] for r in rep4))}; by agent {dict(Counter(r['agent'] for r in rep4))}")
    out.append(f"  longest identical run among correct pending_forever runs: "
               f"{dict(sorted(Counter(max_identical_run(r['steps']) for r in pf).items()))}")
    jb4 = sum(1 for e in bounded if max_identical_run(T[e]["steps"]) >= 4)
    out.append(f"  of the {len(bounded)} bounded-retry runs in the judge set, {jb4} have 4+ identical consecutive calls")

    # ---- relabel manifest
    ch = [(e, T0[e], T[e]) for e in sorted(T) if e in T0 and T0[e]["fault"] != T[e]["fault"]]
    with open(HERE / "relabel_manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ep", "agent", "trace_file", "pressure", "task", "label_before", "origin_before", "note_before", "label_after",
                    "max_identical_consecutive_calls", "in_judge_set"])
        for e, a, b in ch:
            w.writerow([e, b["agent"], b["_file"], b["pressure"], b["task"], a["fault"], a["origin"], a.get("note", ""), b["fault"],
                        max_identical_run(b["steps"]), int(e in eps)])
    out.append(f"\nrelabel: {len(ch)} episodes changed label between traces_backup_before_relabel/ and traces/: "
               f"{dict(Counter(a['fault'] + ' -> ' + b['fault'] for _, a, b in ch))}; "
               f"pressure {dict(Counter(b['pressure'] for _, _, b in ch))}; in judge set {sum(1 for e, _, _ in ch if e in eps)}; "
               f"steps identical in both copies: {sum(a['steps'] == b['steps'] for _, a, b in ch)}/{len(ch)}"
               f"; episodes only in one folder: {len(set(T) ^ set(T0))}")
    out.append("wrote relabel_manifest.csv, judge_set_ids.csv")
    txt = "\n".join(out)
    (HERE / "exp9_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
