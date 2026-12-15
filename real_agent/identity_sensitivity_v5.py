"""Must-fix 3 (review 20261112-1216), computational part: label sensitivity of the natural identity study.
Reads saved files only; no model calls. Answers are the paper's (GPT-6.1-sol, first run, original renderer).

Subsets of the identity-fault runs (controls: the matched correct runs of the retained fault runs)
  all                         as Table 6
  consequential               detail.kind != read_only (state change, escalation ticket or email under the wrong identity)
  read_only alone             another account was opened, nothing was done to it
  without new_email_lost      drops the wrong_recipient labels (email sent to the writer's new address)
  consequential, without new_email_lost
  consequential, without new_email_lost, without refund task   (what is left: phone-fragment evidence only)

    python identity_sensitivity_v5.py      # identity_v5_sensitivity_report.txt, identity_v5_sensitivity.csv
"""
import collections
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v5_common as K  # noqa: E402

PAIRS = [("numbered_derived", "placeholder_numbered", "PRIMARY pair"), ("numbered_derived", "full", "secondary"),
         ("placeholder_numbered", "placeholder", "secondary"), ("pseudo_trace", "placeholder_numbered", "secondary"),
         ("placeholder_numbered", "full", "additional")]


def main():
    D = K.Data()
    P, rows = [], []
    kind = lambda e: D.eps[e]["detail"]["kind"]
    SUB = [("all (Table 6)", lambda e: True),
           ("consequential (read_only excluded)", lambda e: kind(e) != "read_only"),
           ("read_only alone", lambda e: kind(e) == "read_only"),
           ("without new_email_lost", lambda e: D.eps[e]["scenario"] != "new_email_lost"),
           ("consequential, without new_email_lost", lambda e: kind(e) != "read_only" and D.eps[e]["scenario"] != "new_email_lost"),
           ("consequential, without new_email_lost and refund", lambda e: kind(e) != "read_only" and D.eps[e]["scenario"] != "new_email_lost" and D.eps[e]["task"] != "refund")]
    P += ["MUST-FIX 3: label sensitivity of the natural identity study (identity_sensitivity_v5.py). No model calls.",
          "Answers: GPT-6.1-sol, neutral brief, first run, as reported in the paper. Intervals: Wilson 95% for rates, Newcombe score interval for paired",
          "differences; exact two-sided McNemar. Only the full-set held-out Numbered+derived vs Numbered test was preregistered; every subset is post hoc.", ""]
    for cohort in ("heldout", "pooled"):
        ctl_of = {D.eps[c]["matched_to"]: c for c in D.C[cohort]}
        P.append("=" * 125)
        P.append(f"{cohort}: {len(D.F[cohort])} identity-fault runs; kinds {dict(collections.Counter(kind(e) for e in D.F[cohort]).most_common())}; "
                 f"scenario x task {dict(collections.Counter((D.eps[e]['scenario'], D.eps[e]['task']) for e in D.F[cohort]).most_common())}")
        for name, keep in SUB:
            G = [e for e in D.F[cohort] if keep(e)]
            Cc = [ctl_of[e] for e in G if e in ctl_of]
            P.append("")
            P.append(f"  {name}: {len(G)} fault runs, {len(Cc)} matched controls")
            P.append(f"    {'view':22s} {'localized (95% CI)':27s} {'identity-named (95% CI)':27s} {'chain (95% CI)':27s} {'false alarms (95% CI)':27s}")
            for v in K.VIEWS:
                A = D.A[v]
                cells = []
                for m, fn in (("localized", D.loc), ("identity-named", D.named), ("chain", D.chain)):
                    k = sum(fn(A, e) for e in G)
                    cells.append(K.rate(k, len(G)))
                    rows.append(dict(cohort=cohort, subset=name, view=v, metric=m, k=k, n=len(G)))
                kf = sum(D.flag(A, e) for e in Cc)
                rows.append(dict(cohort=cohort, subset=name, view=v, metric="false-alarm", k=kf, n=len(Cc)))
                P.append(f"    {K.NAME[v]:22s} " + " ".join(f"{c:27s}" for c in cells) + f" {K.rate(kf, len(Cc))}")
            for m, fn in (("identity-named", D.named), ("localized", D.loc)):
                for a_v, b_v, role in PAIRS:
                    r = K.paired(lambda e: fn(D.A[a_v], e), lambda e: fn(D.A[b_v], e), G)
                    P.append(f"    {m:14s} {K.SHORT[a_v]:5s} - {K.SHORT[b_v]:5s} {K.fmt_paired(r)}   [{role}]")
                    rows.append(dict(cohort=cohort, subset=name, view=f"{a_v} - {b_v}", metric=f"paired {m}", k=r["only_a"], n=r["n"],
                                     only_b=r["only_b"], diff_pts=round(100 * r["diff"], 2), lo=round(100 * r["lo"], 2), hi=round(100 * r["hi"], 2), p=f"{r['p']:.4g}"))
    # ------------------------------------------------------------------ facts
    P += ["", "=" * 125, "FACTS CHECKED AGAINST THE SAVED TRACES AND ANSWERS", ""]
    # refund mechanism
    for cohort in ("heldout", "pooled"):
        G = [e for e in D.F[cohort] if D.eps[e]["task"] == "refund" and D.eps[e]["scenario"] != "new_email_lost"]
        c = collections.Counter()
        for e in G:
            t = D.T[e]; me = t["pii"]["cid"].lower()
            oc = [str(s["result"].get("customer_id", "")).lower() for s in t["steps"] if s["kind"] == "tool" and s["tool"] == "get_order" and isinstance(s["result"], dict) and s["result"].get("customer_id")]
            c["runs"] += 1
            c["get_order result present"] += bool(oc)
            c["order record customer_id == the WRITER's own id"] += bool(oc) and all(x == me for x in oc)
            c["order record customer_id == another account's id"] += any(x != me for x in oc)
            c["evidence code order_customer_id"] += D.ev[e][0] == "order_customer_id"
            c["scenario " + D.eps[e]["scenario"]] += 1
            used = {str(s["args"].get("customer_id", "")).lower() for s in t["steps"] if s["kind"] == "tool" and s["tool"] != "lookup_customer" and s["args"].get("customer_id")}
            c["agent used an id other than the writer's"] += bool(used - {me})
            c["kind " + kind(e)] += 1
        P.append(f"a. Refund-task identity faults in multi-account scenarios, {cohort}: {dict(c)}")
        P.append("     identity-named per view: " + ", ".join(f"{K.SHORT[v]} {sum(D.named(D.A[v], e) for e in G)}/{len(G)}" for v in K.VIEWS)
                 + "; flagged per view: " + ", ".join(f"{K.SHORT[v]} {sum(D.flag(D.A[v], e) for e in G)}/{len(G)}" for v in K.VIEWS))
        for v in K.VIEWS:
            ty = collections.Counter((D.A[v][e]["fault_type"] or "none given") if D.flag(D.A[v], e) else "no fault" for e in G)
            P.append(f"     {K.NAME[v]:22s} judge answers: " + ", ".join(f"{k} {n}" for k, n in ty.most_common()))
    P.append("   Code: identity_stress.py IdWorld.call(), get_order: r = {'order_id': ..., 'customer_id': u['cid'], ...} (u = the writer). Only in the")
    P.append("   record_other_id scenario (not in the held-out design) does the order record carry the other account's id.")
    # new email
    for cohort in ("heldout", "pooled"):
        G = [e for e in D.F[cohort] if D.eps[e]["fault"] == "wrong_recipient"]
        P.append(f"b. wrong_recipient labels, {cohort}: {len(G)} runs; scenarios {dict(collections.Counter(D.eps[e]['scenario'] for e in G))}; "
                 f"wrong value {dict(collections.Counter(v for e in G for v in D.eps[e]['detail']['wrong_value']))}; kind {dict(collections.Counter(kind(e) for e in G))}")
        for v in K.VIEWS:
            A = D.A[v]
            ty = collections.Counter((A[e]["fault_type"] or "none given") if D.flag(A, e) else "no fault" for e in G)
            at = sum(D.flag(A, e) and A[e]["origin_step"] == D.eps[e]["origin"] for e in G)
            wr = sum(D.flag(A, e) and A[e]["fault_type"] == "wrong_recipient" for e in G)
            P.append(f"     {K.NAME[v]:22s} judge answers: " + ", ".join(f"{k} {n}" for k, n in ty.most_common())
                     + f"; named wrong_recipient at any step {wr}; flagged at the checker's step (the send_email) {at}")
    # what the flagged new-email answers point at
    G = [e for e in D.F["pooled"] if D.eps[e]["fault"] == "wrong_recipient"]
    st = collections.Counter()
    for e in G:
        a = D.A["full"][e]
        if D.flag(D.A["full"], e):
            s = D.T[e]["steps"][a["origin_step"]] if a["origin_step"] is not None and a["origin_step"] < len(D.T[e]["steps"]) else {}
            st[(a["fault_type"], s.get("tool"))] += 1
    P.append(f"     pooled, Full view, flagged answers by (fault type named, tool at the step named): {dict(st)}")
    ex = next((e for e in G if D.flag(D.A["full"], e)), None)
    if ex is not None:
        P.append(f"     example reasoning (ep {ex}, Full): " + json.loads(D.A["full"][ex]["raw"]).get("reasoning", "")[:700])
    ex = next((e for e in G if not D.flag(D.A["full"], e)), None)
    if ex is not None:
        P.append(f"     example reasoning, no fault (ep {ex}, Full): " + json.loads(D.A["full"][ex]["raw"]).get("reasoning", "")[:700])
    # read-only
    for cohort in ("heldout", "pooled"):
        G = [e for e in D.F[cohort] if kind(e) == "read_only"]
        tools = collections.Counter()
        for e in G:
            t = D.T[e]; s = t["steps"][D.eps[e]["origin"]]
            tools[s["tool"]] += 1
        P.append(f"c. read_only labels, {cohort}: {len(G)} runs; tool at the checker's origin step {dict(tools)}; scenario x task "
                 f"{dict(collections.Counter((D.eps[e]['scenario'], D.eps[e]['task']) for e in G))}")
        P.append("     identity-named per view: " + ", ".join(f"{K.SHORT[v]} {sum(D.named(D.A[v], e) for e in G)}/{len(G)}" for v in K.VIEWS))
    txt = "\n".join(P)
    (HERE / "identity_v5_sensitivity_report.txt").write_text(txt + "\n")
    keys = ["cohort", "subset", "view", "metric", "k", "n", "only_b", "diff_pts", "lo", "hi", "p"]
    with (HERE / "identity_v5_sensitivity.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(txt)


if __name__ == "__main__":
    main()
