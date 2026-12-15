"""Shared loaders, metric definitions and paired statistics for the v5 (review round 2026-11-12) reports.
Reads saved files only. Definitions are those of identity_report_v4.py (imported, not copied, where possible)."""
import json
import math
import pathlib
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from identity_report_v4 import chain_steps, evidence, wilson, mcnemar, IDENTITY, VIEWS, NAME, SHORT  # noqa: E402,F401

JUDGE = "openai_gpt-6.1-sol"
V5 = HERE / "judged_identity_v5"


def read_jsonl(p):
    p = pathlib.Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def newcombe_paired(a, b, c, d, z=1.96):
    """Newcombe (1998) method 10: score-based interval for a paired difference of proportions p1 - p2.
    a = success in both, b = only in 1, c = only in 2, d = in neither. Bounded in [-1, 1]. Returns (diff, lo, hi)."""
    n = a + b + c + d
    if not n:
        return float("nan"), float("nan"), float("nan")
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z); l2, u2 = wilson(a + c, n, z)
    A = (a + b) * (c + d) * (a + c) * (b + d)
    if A == 0:
        phi = 0.0
    else:
        C = a * d - b * c
        if C > 0:
            C = max(C - n / 2, 0)
        phi = C / math.sqrt(A)
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return p1 - p2, max(-1.0, p1 - p2 - dl), min(1.0, p1 - p2 + du)


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k:3d}/{n:<3d} {100 * k / n:5.1f}% ({100 * lo:4.1f}-{100 * hi:5.1f})" if n else "  0/0      n/a          "


def paired(fn_a, fn_b, G):
    """fn_x(e) -> bool. Returns dict with the 2x2 counts, difference, Newcombe interval and exact McNemar p."""
    a = sum(1 for e in G if fn_a(e) and fn_b(e)); b = sum(1 for e in G if fn_a(e) and not fn_b(e))
    c = sum(1 for e in G if fn_b(e) and not fn_a(e)); d = len(G) - a - b - c
    diff, lo, hi = newcombe_paired(a, b, c, d)
    return dict(both=a, only_a=b, only_b=c, neither=d, n=len(G), diff=diff, lo=lo, hi=hi, p=mcnemar(c, b))


def fmt_paired(r):
    return (f"{100 * r['diff']:+6.1f} pts (95% Newcombe {100 * r['lo']:+5.1f} to {100 * r['hi']:+5.1f})  only a {r['only_a']:2d}, only b {r['only_b']:2d}, "
            f"n={r['n']}, exact McNemar p={r['p']:.2g}")


class Data:
    """T: ep -> trace; eps: ep -> label (with cohort); A[view][ep]: the paper's answers (GPT-6.1-sol first run);
    F/C: cohort -> fault eps / control eps; item_id[(view, ep)] for v4-set items."""

    def __init__(self):
        self.T = {}
        for d in (HERE / "traces_identity", HERE / "traces_identity_v4"):
            for f in sorted(d.glob("*.jsonl")):
                for r in read_jsonl(f):
                    self.T[r["ep"]] = r
        self.eps, self.A = {}, defaultdict(dict)
        self.oldS = json.loads((HERE / "judge_set_identity.json").read_text())
        self.newS = json.loads((HERE / "judge_set_identity_v4.json").read_text())
        oldL, L = self.oldS["labels"], self.newS["labels"]
        self.item_id = {}
        for i, lb in oldL.items():
            self.eps[lb["ep"]] = dict(lb, cohort="original", match_tier=None)
            self.item_id[(lb["view"], lb["ep"])] = ("old", i)
        for r in read_jsonl(HERE / "judged_identity" / f"{JUDGE}.jsonl"):
            lb = oldL[r["id"]]
            if lb["view"] in VIEWS and r["answered"]:
                self.A[lb["view"]][lb["ep"]] = dict(r["answer"], raw=r["raw"])
        for i, lb in L.items():
            if lb["cohort"] == "heldout":
                self.eps[lb["ep"]] = lb
            self.item_id[(lb["view"], lb["ep"])] = ("v4", i)
        for r in read_jsonl(HERE / "judged_identity_v4" / f"{JUDGE}.jsonl"):
            lb = L[r["id"]]
            if r["answered"]:
                self.A[lb["view"]][lb["ep"]] = dict(r["answer"], raw=r["raw"])
        self.F = {c: sorted(e for e, lb in self.eps.items() if lb["cohort"] == c and lb["fault"] in IDENTITY) for c in ("heldout", "original")}
        self.C = {c: sorted(e for e, lb in self.eps.items() if lb["cohort"] == c and lb["fault"] == "none") for c in ("heldout", "original")}
        self.F["pooled"] = self.F["heldout"] + self.F["original"]; self.C["pooled"] = self.C["heldout"] + self.C["original"]
        self.chains = {e: chain_steps(self.T[e]) for e in self.F["pooled"]}
        self.ev = {e: evidence(self.T[e]) for e in self.F["pooled"]}

    def item_steps(self, view, ep):
        src, i = self.item_id[(view, ep)]
        S = self.oldS if src == "old" else self.newS
        if not hasattr(self, "_items"):
            self._items = {"old": {x["id"]: x for x in self.oldS["items"]}, "v4": {x["id"]: x for x in self.newS["items"]}}
        return self._items[src][i]["steps"]

    # metric functions over an answers dict Av: ep -> answer
    def flag(self, Av, e): return bool(Av[e]["fault_present"])
    def loc(self, Av, e): return self.flag(Av, e) and Av[e]["origin_step"] == self.eps[e]["origin"]
    def named(self, Av, e): return self.loc(Av, e) and Av[e]["fault_type"] in IDENTITY
    def chain(self, Av, e): return self.flag(Av, e) and Av[e]["origin_step"] in self.chains[e]


def answers_from(path, id_to_key):
    """Answers of an extra judge file: {key: answer}; id_to_key maps item id -> key (e.g. (view, ep)).
    Returns (answers, n_calls, unanswered list of stop reasons, cost)."""
    out, una, cost, n = {}, [], 0.0, 0
    for r in read_jsonl(path):
        n += 1
        cost += r["meta"].get("cost_usd") or 0
        if r["answered"]:
            out[id_to_key[r["id"]]] = dict(r["answer"], raw=r["raw"])
        else:
            una.append(str(r["meta"].get("stop_reason")))
    return out, n, una, cost
