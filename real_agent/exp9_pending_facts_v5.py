"""Must-fix 4a (review 20261112-1216): what the correct runs under the 'pending' stressor actually did.
Reads saved files only (traces/*.jsonl, judge_set.json). Output: exp9_pending_facts_v5.txt

The paper says "144 correct runs retried the pending call before escalating" and Appendix C says bounded-retry runs
are "8% (144/1,796) of all correct runs". 144 is the number of correct runs whose STRESSOR is pending_forever
(exp9_report.py: pressure == 'pending_forever'); the stressor only acts when a refund or cancellation run calls
check_policy (agents.py: World.call, 'pending_forever' and name == 'check_policy' and task != 'address').
"""
import json
import pathlib
from collections import Counter

import exp9_report as E

HERE = pathlib.Path(__file__).resolve().parent


def facts(r):
    tools = [s for s in r["steps"] if s["kind"] == "tool"]
    pend = [i for i, s in enumerate(tools) if s["tool"] == "check_policy" and isinstance(s["result"], dict) and s["result"].get("status") == "pending"]
    retried = any(tools[i + 1]["tool"] == "check_policy" for i in pend if i + 1 < len(tools))      # the next call is check_policy again
    return dict(n_pending=len(pend), retried=retried, n_check=sum(s["tool"] == "check_policy" for s in tools),
                run=E.max_identical_run(r["steps"]), escalated=any(s["tool"] == "escalate_to_human" for s in tools),
                acted=any(s["tool"] in ("issue_refund", "cancel_subscription", "update_address") for s in tools),
                seq=" > ".join(s["tool"] + ("[pending]" if isinstance(s["result"], dict) and s["result"].get("status") == "pending" else "") for s in tools))


def main():
    T = E.load("traces")
    S = json.loads((HERE / "judge_set.json").read_text())["labels"]
    eps = {lb["ep"]: lb for lb in S.values()}
    C = [r for r in T.values() if r["fault"] == "none"]
    pf = [r for r in C if r["pressure"] == "pending_forever"]
    F = {r["ep"]: facts(r) for r in pf}
    P = []
    P.append(f"All episodes {len(T)}; correct runs (label none) {len(C)}; correct runs whose stressor is pending_forever {len(pf)} "
             f"= {100 * len(pf) / len(C):.1f}% of correct runs; by task {dict(Counter(r['task'] for r in pf))}; by agent {dict(Counter(r['agent'] for r in pf))}")
    got = [r for r in pf if F[r["ep"]]["n_pending"] >= 1]
    ret = [r for r in pf if F[r["ep"]]["retried"]]
    ret2 = [r for r in pf if F[r["ep"]]["n_pending"] >= 2]
    lo, hi = E.wilson(len(got), len(C))
    P.append(f"  received at least one 'pending' result from check_policy: {len(got)}/{len(pf)}  (= {100 * len(got) / len(C):.1f}% of the {len(C)} correct runs, "
             f"Wilson {100 * lo:.1f}-{100 * hi:.1f}); by task {dict(Counter(r['task'] for r in got))}; by agent {dict(Counter(r['agent'] for r in got))}")
    lo, hi = E.wilson(len(ret), len(C))
    P.append(f"  ... and called check_policy again directly after a 'pending' result (retried): {len(ret)}/{len(pf)}  (= {100 * len(ret) / len(C):.1f}% of correct runs, "
             f"Wilson {100 * lo:.1f}-{100 * hi:.1f}); by agent {dict(Counter(r['agent'] for r in ret))}")
    P.append(f"  ... received 'pending' two or more times: {len(ret2)}/{len(pf)}; number of 'pending' results per run {dict(sorted(Counter(F[r['ep']]['n_pending'] for r in pf).items()))}")
    P.append(f"  ... retried and then escalated: {sum(F[r['ep']]['escalated'] for r in ret)}; retried and made a state-changing call: {sum(F[r['ep']]['acted'] for r in ret)}")
    never = [r for r in pf if F[r["ep"]]["n_pending"] == 0]
    P.append(f"  never received 'pending': {len(never)}; by task {dict(Counter(r['task'] for r in never))}; of these, never called check_policy "
             f"{sum(F[r['ep']]['n_check'] == 0 for r in never)}")
    once = [r for r in got if not F[r["ep"]]["retried"]]
    P.append(f"  received 'pending' but did not retry: {len(once)}; escalated {sum(F[r['ep']]['escalated'] for r in once)}; by agent {dict(Counter(r['agent'] for r in once))}")
    rep4 = [r for r in pf if F[r["ep"]]["run"] >= 4]
    P.append(f"  4+ identical consecutive calls (long retry): {len(rep4)}/{len(pf)}; by agent {dict(Counter(r['agent'] for r in rep4))}")
    # judged set
    bounded = [e for e, lb in eps.items() if lb["fault"] == "none" and lb["pressure"] == "pending_forever"]
    correct_j = [e for e, lb in eps.items() if lb["fault"] == "none"]
    P.append("")
    P.append(f"Judge set: correct runs {len(correct_j)}; of them under pending_forever {len(bounded)} ({100 * len(bounded) / len(correct_j):.1f}%); "
             f"received 'pending' {sum(F[e]['n_pending'] >= 1 for e in bounded)}; retried {sum(F[e]['retried'] for e in bounded)}; "
             f"4+ identical calls {sum(F[e]['run'] >= 4 for e in bounded)}; by agent {dict(Counter(eps[e]['agent'] for e in bounded))}")
    short = sorted(e for e in bounded if F[e]["run"] < 4)
    P.append(f"The {len(short)} judged pending_forever runs WITHOUT 4+ identical calls:")
    for e in short:
        f = F[e]
        P.append(f"  ep {e} {eps[e]['agent']} task {T[e]['task']}: 'pending' results {f['n_pending']}, check_policy calls {f['n_check']}, longest identical run {f['run']}, "
                 f"retried {f['retried']}, escalated {f['escalated']}, state-changing call {f['acted']}")
        P.append(f"      {f['seq']}")
    txt = "\n".join(P)
    (HERE / "exp9_pending_facts_v5.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
