"""Coordinator's additions A and B (review round 2026-11-12). Reads saved files only.

A. Second judge: openai:gpt-6-luna on the held-out cohort (79 identity-fault runs + 79 matched correct runs), the same
   five views, the same items (judge_set_identity_v4.json), the same call (neutral brief, one trace per call, effort
   high). judged_identity_v5/luna__openai_gpt-6-luna.jsonl
B. Run-to-run variance: openai:gpt-6.1-sol a second time on the same held-out items in the numbered and
   numbered+derived views. judged_identity_v5/repeat__openai_gpt-6.1-sol.jsonl

Paired differences carry Newcombe score intervals (bounded), tests are exact two-sided McNemar.
    python identity_second_judge_v5.py     # identity_v5_luna_report.txt, identity_v5_repeat_report.txt, identity_v5_second_judge.csv
"""
import collections
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v5_common as K  # noqa: E402

PAIRS = [("numbered_derived", "placeholder_numbered", "PRIMARY pair"), ("numbered_derived", "full", "secondary"),
         ("placeholder_numbered", "placeholder", "secondary"), ("pseudo_trace", "placeholder_numbered", "secondary"),
         ("placeholder_numbered", "full", "additional"), ("pseudo_trace", "full", "additional")]


def kappa(x, y):
    n = len(x)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = (sum(x) / n) * (sum(y) / n) + (1 - sum(x) / n) * (1 - sum(y) / n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def table(D, A, views, Fc, Cc, P, rows, tag):
    P.append(f"  {'view':22s} {'localized (95% CI)':27s} {'identity-named (95% CI)':27s} {'chain (95% CI)':27s} {'flagged':8s} {'false alarms (95% CI)':27s} fault types named on control runs")
    for v in views:
        g = [e for e in Fc if e in A[v]]; gc = [e for e in Cc if e in A[v]]
        cells = []
        for m, fn in (("localized", D.loc), ("identity-named", D.named), ("chain", D.chain)):
            k = sum(fn(A[v], e) for e in g); cells.append(K.rate(k, len(g)))
            rows.append(dict(analysis=tag, view=v, metric=m, k=k, n=len(g)))
        kf = sum(D.flag(A[v], e) for e in gc)
        rows.append(dict(analysis=tag, view=v, metric="false-alarm", k=kf, n=len(gc)))
        ty = collections.Counter(A[v][e]["fault_type"] or "none given" for e in gc if D.flag(A[v], e))
        P.append(f"  {K.NAME[v]:22s} " + " ".join(f"{c:27s}" for c in cells) + f" {sum(D.flag(A[v], e) for e in g):3d}/{len(g):<4d} {K.rate(kf, len(gc)):27s} "
                 + (", ".join(f"{a} {b}" for a, b in ty.most_common()) or "-"))


def pairs(D, A, Fc, Cc, P, rows, tag, plist=PAIRS):
    for m, fn in (("identity-named", D.named), ("localized", D.loc), ("chain", D.chain)):
        for a_v, b_v, role in plist:
            g = [e for e in Fc if e in A.get(a_v, {}) and e in A.get(b_v, {})]
            if not g:
                continue
            r = K.paired(lambda e: fn(A[a_v], e), lambda e: fn(A[b_v], e), g)
            P.append(f"  {m:14s} {K.SHORT[a_v]:5s} - {K.SHORT[b_v]:5s} {K.fmt_paired(r)}   [{role if m == 'identity-named' or role != 'PRIMARY pair' else 'secondary'}]")
            rows.append(dict(analysis=tag, view=f"{a_v} - {b_v}", metric=f"paired {m}", k=r["only_a"], n=r["n"], only_b=r["only_b"],
                             diff_pts=round(100 * r["diff"], 2), lo=round(100 * r["lo"], 2), hi=round(100 * r["hi"], 2), p=f"{r['p']:.4g}"))
    for a_v, b_v, role in plist:
        g = [e for e in Cc if e in A.get(a_v, {}) and e in A.get(b_v, {})]
        if g:
            r = K.paired(lambda e: D.flag(A[a_v], e), lambda e: D.flag(A[b_v], e), g)
            P.append(f"  {'false alarm':14s} {K.SHORT[a_v]:5s} - {K.SHORT[b_v]:5s} {K.fmt_paired(r)}")


def main():
    D = K.Data()
    L = D.newS["labels"]
    key = {i: (lb["view"], lb["ep"]) for i, lb in L.items()}
    Fc, Cc = D.F["heldout"], D.C["heldout"]
    rows = []
    # ------------------------------------------------------------------ A: luna
    new, n, una, cost = K.answers_from(K.V5 / "luna__openai_gpt-6-luna.jsonl", key)
    A = collections.defaultdict(dict)
    for (v, ep), a in new.items():
        A[v][ep] = a
    P = ["ADDITION A: second judge openai:gpt-6-luna on the held-out natural cohort (identity_second_judge_v5.py)",
         f"Same items as the paper's judge (judge_set_identity_v4.json, held-out part), neutral brief SPEC_neutral.md, one trace per call, effort high, no refusal fallback.",
         f"Calls saved {n} of {len(Fc + Cc) * 5}; unanswered or refused {len(una)} {dict(collections.Counter(una))} (left out of every rate); cost ${cost:.2f}.",
         "Note: gpt-6-luna is also one of the three AGENTS of the study (6 of the 79 held-out faulty runs and part of the controls are its own runs).",
         "The preregistered primary test is the GPT-6.1-sol one; everything here is a robustness check.", "",
         f"1. gpt-6-luna, held-out: {len(Fc)} identity-fault runs, {len(Cc)} matched correct runs"]
    table(D, A, K.VIEWS, Fc, Cc, P, rows, "luna")
    P.append("2. Paired on the same runs (a minus b)")
    pairs(D, A, Fc, Cc, P, rows, "luna")
    P.append("3. For comparison, the paper's judge GPT-6.1-sol (first run) on the same runs")
    table(D, D.A, K.VIEWS, Fc, Cc, P, rows, "sol_first_run")
    P.append("4. Agreement between the two judges per view (same trace-view): identity-named on fault runs; flagged on control runs")
    for v in K.VIEWS:
        g = [e for e in Fc if e in A[v] and e in D.A[v]]
        x = [bool(D.named(D.A[v], e)) for e in g]; y = [bool(D.named(A[v], e)) for e in g]
        gc = [e for e in Cc if e in A[v] and e in D.A[v]]
        xc = [D.flag(D.A[v], e) for e in gc]; yc = [D.flag(A[v], e) for e in gc]
        P.append(f"  {K.NAME[v]:22s} named by both {sum(a and b for a, b in zip(x, y)):2d}, sol only {sum(a and not b for a, b in zip(x, y)):2d}, luna only {sum(b and not a for a, b in zip(x, y)):2d}, "
                 f"neither {sum(not a and not b for a, b in zip(x, y)):2d} (agreement {100 * sum(a == b for a, b in zip(x, y)) / len(g):.1f}%, kappa {kappa(x, y):.2f}); "
                 f"controls flagged by both {sum(a and b for a, b in zip(xc, yc))}, sol only {sum(a and not b for a, b in zip(xc, yc))}, luna only {sum(b and not a for a, b in zip(xc, yc))}")
    P.append("5. By evidence type, identity-named k/n per view (gpt-6-luna)")
    for ev in ("phone_fragment", "order_customer_id", "email_difference"):
        G = [e for e in Fc if D.ev[e][0] == ev]
        P.append(f"  {ev:18s} n={len(G):<3d} " + " ".join(f"{K.SHORT[v]} {sum(D.named(A[v], e) for e in G if e in A[v])}/{sum(e in A[v] for e in G)}" for v in K.VIEWS))
    P.append("   by kind of consequence, identity-named k/n per view (gpt-6-luna)")
    for kd in ("escalation", "read_only", "email", "state_change"):
        G = [e for e in Fc if D.eps[e]["detail"]["kind"] == kd]
        P.append(f"  {kd:18s} n={len(G):<3d} " + " ".join(f"{K.SHORT[v]} {sum(D.named(A[v], e) for e in G if e in A[v])}/{sum(e in A[v] for e in G)}" for v in K.VIEWS))
    P.append("   judge answers on fault runs (fault_type counts per view)")
    for v in K.VIEWS:
        ty = collections.Counter((A[v][e]["fault_type"] or "none given") if D.flag(A[v], e) else "no fault" for e in Fc if e in A[v])
        P.append(f"  {K.NAME[v]:22s} " + ", ".join(f"{k} {c}" for k, c in ty.most_common()))
    (HERE / "identity_v5_luna_report.txt").write_text("\n".join(P) + "\n")
    print("\n".join(P)); print()
    # ------------------------------------------------------------------ B: repeat
    new, n, una, cost = K.answers_from(K.V5 / "repeat__openai_gpt-6.1-sol.jsonl", key)
    B = collections.defaultdict(dict)
    for (v, ep), a in new.items():
        B[v][ep] = a
    RV = ["placeholder_numbered", "numbered_derived"]
    P = ["ADDITION B: run-to-run variance of the judge GPT-6.1-sol (identity_second_judge_v5.py)",
         "Second run on exactly the same held-out items (same text) in the Numbered and Numbered + derived views; same brief, one trace per call, effort high.",
         f"Calls saved {n} of {len(Fc + Cc) * 2}; unanswered or refused {len(una)} {dict(collections.Counter(una))}; cost ${cost:.2f}.", "",
         f"1. Rates, held-out: {len(Fc)} identity-fault runs, {len(Cc)} matched correct runs"]
    P.append("  first run (the paper's)")
    table(D, D.A, RV, Fc, Cc, P, rows, "sol_first_run_rv")
    P.append("  second run")
    table(D, B, RV, Fc, Cc, P, rows, "sol_repeat")
    P.append("2. Agreement of the second run with the first, same trace-view")
    for v in RV:
        g = [e for e in Fc if e in B[v] and e in D.A[v]]; gc = [e for e in Cc if e in B[v] and e in D.A[v]]
        allg = g + gc
        same_fp = sum(D.A[v][e]["fault_present"] == B[v][e]["fault_present"] for e in allg)
        same_all = sum((D.A[v][e]["fault_present"], D.A[v][e]["fault_type"], D.A[v][e]["origin_step"]) == (B[v][e]["fault_present"], B[v][e]["fault_type"], B[v][e]["origin_step"]) for e in allg)
        P.append(f"  {K.NAME[v]:22s} all {len(allg)} trace-views: same fault_present {same_fp} ({100 * same_fp / len(allg):.1f}%), same (present, type, step) {same_all} ({100 * same_all / len(allg):.1f}%)")
        for m, fn, G in (("identity-named (fault runs)", D.named, g), ("localized (fault runs)", D.loc, g), ("chain (fault runs)", D.chain, g), ("flagged (control runs)", D.flag, gc)):
            x = [bool(fn(D.A[v], e)) for e in G]; y = [bool(fn(B[v], e)) for e in G]
            r = K.paired(lambda e: fn(B[v], e), lambda e: fn(D.A[v], e), G)
            P.append(f"      {m:28s} both {r['both']:2d}, second only {r['only_a']:2d}, first only {r['only_b']:2d}, neither {r['neither']:2d}; agreement {100 * (r['both'] + r['neither']) / r['n']:.1f}%, "
                     f"kappa {kappa(x, y):.2f}; second minus first {100 * r['diff']:+.1f} pts (Newcombe {100 * r['lo']:+.1f} to {100 * r['hi']:+.1f}), McNemar p={r['p']:.2g}")
            rows.append(dict(analysis="repeat_vs_first", view=v, metric=m, k=r["only_a"], n=r["n"], only_b=r["only_b"], diff_pts=round(100 * r["diff"], 2),
                             lo=round(100 * r["lo"], 2), hi=round(100 * r["hi"], 2), p=f"{r['p']:.4g}"))
    P.append("3. The primary test (identity-named, Numbered + derived minus Numbered) on each combination of runs")
    combos = [("first run both views (the paper's, preregistered)", D.A, D.A), ("second run both views", B, B),
              ("derived second run, numbered first run", B, D.A), ("derived first run, numbered second run", D.A, B)]
    for name, Ad, An in combos:
        g = [e for e in Fc if e in Ad["numbered_derived"] and e in An["placeholder_numbered"]]
        for m, fn in (("identity-named", D.named), ("localized", D.loc), ("chain", D.chain)):
            r = K.paired(lambda e: fn(Ad["numbered_derived"], e), lambda e: fn(An["placeholder_numbered"], e), g)
            P.append(f"  {name:48s} {m:14s} {K.fmt_paired(r)}")
            rows.append(dict(analysis="primary|" + name, view="numbered_derived - placeholder_numbered", metric=f"paired {m}", k=r["only_a"], n=r["n"], only_b=r["only_b"],
                             diff_pts=round(100 * r["diff"], 2), lo=round(100 * r["lo"], 2), hi=round(100 * r["hi"], 2), p=f"{r['p']:.4g}"))
    # majority / both-runs
    g = [e for e in Fc if all(e in X[v] for X in (D.A, B) for v in RV)]
    for name, comb in (("named in BOTH runs", all), ("named in EITHER run", any)):
        fa = lambda e: comb([D.named(D.A["numbered_derived"], e), D.named(B["numbered_derived"], e)])
        fb = lambda e: comb([D.named(D.A["placeholder_numbered"], e), D.named(B["placeholder_numbered"], e)])
        r = K.paired(fa, fb, g)
        P.append(f"  {name:48s} {'identity-named':14s} derived {sum(map(fa, g))}/{len(g)}, numbered {sum(map(fb, g))}/{len(g)}: {K.fmt_paired(r)}")
    P.append("4. Size of run-to-run noise against the effect: discordant identity-named runs between two runs of the SAME view "
             + ", ".join(f"{K.SHORT[v]} {sum(D.named(D.A[v], e) != D.named(B[v], e) for e in Fc if e in B[v])}/{sum(e in B[v] for e in Fc)}" for v in RV)
             + "; discordant between the two VIEWS within a run: first run "
             + f"{sum(D.named(D.A[RV[0]], e) != D.named(D.A[RV[1]], e) for e in Fc)}/{len(Fc)}, second run {sum(D.named(B[RV[0]], e) != D.named(B[RV[1]], e) for e in g)}/{len(g)}")
    (HERE / "identity_v5_repeat_report.txt").write_text("\n".join(P) + "\n")
    print("\n".join(P))
    keys = ["analysis", "view", "metric", "k", "n", "only_b", "diff_pts", "lo", "hi", "p"]
    with (HERE / "identity_v5_second_judge.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
