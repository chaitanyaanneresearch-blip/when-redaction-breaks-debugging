"""Upper-bound linkage attackers (no model calls). Adds to linkage_v2.py, which is imported unchanged.

Review objection (must-fix 6): linkage_v2's attacker (rare shared field values and word bigrams) discards field roles,
and its F1 is higher after redaction than on full traces, so its numbers are hard to read as privacy. Two attackers
are added on the same corpus (sim.py, seed 7, 4,000 traces), the same views and the same three detectors:

  ORACLE  ground-truth upper bound on linking through readable identifiers. Uses the planted-PII inventory of each
          trace (t['pii'], which the attacker of a real system does not have). An identifier of a trace is "readable"
          in a view if sim.py's count() finds its full string in the rendered trace (the leakage() test). Two traces
          are linked if they share a readable identifier (lower-cased value). No rarity cutoff.
            ORACLE-own : only the writer's own identifiers (name, email, phone, address, customer id, spelled-out email)
            ORACLE-any : every planted identifier, also related / wrong customer ids, wrong emails, new addresses
          A token (numbered, hashed) is not a readable identifier, so ORACLE says nothing about the global-key
          pseudonym; SCHEMA below covers that.
  SCHEMA  schema-aware attacker, no ground truth. It knows the tool schema and groups traces on the values of
          identifying fields as rendered:
            SCHEMA-id  : customer_id of the lookup_customer result (the writer's account), exact match, no cutoff
            SCHEMA-rec : customer_id, email, phone, address and name of the lookup_customer result plus the
                         lookup's email argument, each as (field, value); no cutoff, and with the cutoff df <= 10
                         (the busiest user's trace count, as in the paper) to drop shared names
          A value that is nothing but a redaction placeholder without identity across traces (<TYPE> or <TYPE_n>)
          is dropped: the attacker knows the token format. Hashed tokens (<TYPE_xxxxxxxx>, h_xxxxxxxx) are kept as
          they are: a per-trace key makes them unique to the trace, a global key makes them a join key. In a value
          that mixes tokens and text (Presidio leaves e.g. '7290 <LOCATION_2>'), numbered tokens are collapsed to
          their type and the rest is kept.
  U       linkage_v2's canonicalizing attacker, recomputed here for the same rows (label-free cutoff, paper cutoff,
          best F1 on the grid).

Precision, recall and F1 are over trace pairs; a true link is two traces of the same user.
Generic helpers (pair_scores, curve_generic, label_free_hi) take the truth matrix as an argument and are reused by
real_agent/identity_privacy_v5.py for the natural cohorts.

    python linkage_v3.py        # linkage_v3_report.txt, results/linkage_v3_points.csv
"""
import collections
import csv
import gzip
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BARE = re.compile(r"^<[A-Z]+(?:_\d{1,4})?>$")
NUMTOK = re.compile(r"<([A-Z]+)_\d{1,4}>")


# ---------------------------------------------------------------- generic helpers (truth passed in)
def truth_matrix(groups, n):
    T = np.zeros((n, n), dtype=bool)
    for ids in groups:
        T[np.ix_(ids, ids)] = True
    np.fill_diagonal(T, False)
    return T


def prf(tp, pred, n_true):
    p = tp / pred if pred else float("nan")
    r = tp / n_true if n_true else float("nan")
    f = 2 * tp / (pred + n_true) if (pred + n_true) else float("nan")
    return p, r, f


def pair_scores(feats, TRUE, hi=None):
    """Link every pair of traces that shares a feature with 2 <= df (<= hi if given). Returns (tp, predicted)."""
    n = len(feats)
    inv = collections.defaultdict(list)
    for i, s in enumerate(feats):
        for x in s:
            inv[x].append(i)
    M = np.zeros((n, n), dtype=bool)
    for ids in inv.values():
        if len(ids) >= 2 and (hi is None or len(ids) <= hi):
            M[np.ix_(ids, ids)] = True
    np.fill_diagonal(M, False)
    return int((M & TRUE).sum()) // 2, int(M.sum()) // 2


def label_free_hi(df):
    h = collections.Counter(df.values())
    k = 2
    while h[k + 1] < h[k]:
        k += 1
    return k


def curve_generic(feats, TRUE, grid, extra=()):
    """As linkage_v2.curve but for any corpus. Returns ({hi: (tp, pred)}, label-free hi)."""
    n = len(feats)
    df = collections.Counter(x for s in feats for x in s)
    hi_star = label_free_hi(df)
    his = sorted(set(grid) | {hi_star} | set(extra))
    by_df = collections.defaultdict(list)
    inv = collections.defaultdict(list)
    for i, s in enumerate(feats):
        for x in s:
            if 2 <= df[x] <= his[-1]:
                inv[x].append(i)
    for ids in inv.values():
        by_df[len(ids)].append(ids)
    M = np.zeros((n, n), dtype=bool)
    out, prev = {}, 1
    for hi in his:
        for k in range(prev + 1, hi + 1):
            for ids in by_df.get(k, ()):
                M[np.ix_(ids, ids)] = True
        prev = hi
        np.fill_diagonal(M, False)
        out[hi] = (int((M & TRUE).sum()) // 2, int(M.sum()) // 2)
    return out, hi_star


# ---------------------------------------------------------------- the two new attackers
OWN = ("name", "email", "phone", "address", "cid", "email_spelled_out")


def oracle_features(t, steps, S, own_only):
    """Planted identifiers of the trace whose full string is readable in the rendered steps."""
    red = S["flat"](steps)
    out = set()
    for k, val in t["pii"].items():
        if not val or not isinstance(val, str) or k in ("phone_last4", "first"):
            continue
        if own_only and k not in OWN:
            continue
        kind = S["KIND"].get(k, k)
        if S["count"](val, red, kind) > 0:
            out.add(f"{kind}:{val.lower()}")
    return out


def schema_value(v):
    if not isinstance(v, str):
        return None
    v = v.strip().lower()
    if not v or BARE.match(v.upper()):
        return None
    return NUMTOK.sub(lambda m: f"<{m.group(1)}>", v.upper()).lower() if "<" in v else v


def schema_features(steps, keys=("customer_id", "email", "phone", "address", "name")):
    out = set()
    for s in steps:
        if s.get("kind") != "tool" or s.get("tool") != "lookup_customer":
            continue
        r = s.get("result")
        recs = [r] if isinstance(r, dict) and "matches" not in r else (r or {}).get("matches", []) if isinstance(r, dict) else []
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            for k in keys:
                v = schema_value(rec.get(k))
                if v:
                    out.add(f"{k}={v}")
        if "email" in keys and isinstance(s.get("args"), dict):
            v = schema_value(s["args"].get("email"))
            if v:
                out.add(f"email={v}")
    return out


def main():
    import linkage_v2 as L2
    P, S, corpus = L2.P, L2.S, L2.corpus
    P.RAWD = json.load(gzip.open(P.RAW, "rt"))["detections"]
    N, TRUE, NT = L2.N, L2.TRUE, L2.N_TRUE
    CH = NT / L2.ALL_PAIRS
    rows, lines = [], []
    lines += [f"Upper-bound linkage attackers. Corpus: sim.py seed {S['SEED']}, {N} traces; {NT} same-user trace pairs of {L2.ALL_PAIRS} "
              f"(chance precision {100*CH:.3f}%).",
              "P = precision of predicted links, R = recall of same-user pairs, F1, in %; pairs = predicted links.",
              "ORACLE-own / ORACLE-any: pairs sharing a readable planted identifier (ground truth inventory; own = the writer's own identifiers).",
              "SCHEMA-id: same rendered customer_id in the lookup result. SCHEMA-rec: same rendered customer_id, email, phone, address or name "
              "in the lookup result (or lookup email argument); 'rec<=10' applies the paper's df cutoff.",
              "U: linkage_v2's canonicalizing attacker at its label-free cutoff, the paper cutoff (10) and its best-F1 cutoff (labels).", ""]
    hdr = (f"{'detector':30s} {'view':22s} | " + " | ".join(f"{n:^24s}" for n in
           ("ORACLE-own", "ORACLE-any", "SCHEMA-id", "SCHEMA-rec", "SCHEMA-rec<=10", "U label-free", "U paper cutoff", "U best F1")))
    sub = f"{'':30s} {'':22s} | " + " | ".join(f"{'P':>6s} {'R':>6s} {'F1':>6s} {'pairs':>6s}" for _ in range(8))
    lines += [hdr, sub]

    def cell(tp, pred):
        p, r, f = prf(tp, pred, NT)
        return f"{100*p:6.1f} {100*r:6.1f} {100*f:6.1f} {pred:6d}" if pred else f"{'n/a':>6s} {0.0:6.1f} {0.0:6.1f} {0:6d}"

    def do(det_name, view_name, V, with_u=True):
        res = {}
        res["ORACLE-own"] = pair_scores([oracle_features(t, v, S, True) for t, v in zip(corpus, V)], TRUE)
        res["ORACLE-any"] = pair_scores([oracle_features(t, v, S, False) for t, v in zip(corpus, V)], TRUE)
        res["SCHEMA-id"] = pair_scores([schema_features(v, ("customer_id",)) for v in V], TRUE)
        rec = [schema_features(v) for v in V]
        res["SCHEMA-rec"] = pair_scores(rec, TRUE)
        res["SCHEMA-rec<=10"] = pair_scores(rec, TRUE, hi=L2.PAPER_HI)
        fs = [S["link_features"](v) for v in V]
        if with_u:
            f1 = [S["link_features"](L2.canon_renumber(v)) for v in V]
            f2 = [S["link_features"](L2.canon_type(v)) for v in V]
            fs = [a | b | c for a, b, c in zip(fs, f1, f2)]
        cv, hi_star, _ = L2.curve(fs, L2.GRID)
        pts = L2.points(cv, hi_star, L2.GRID)
        for nm, key in (("U label-free", "label_free"), ("U paper cutoff", "paper"), ("U best F1", "best_f1")):
            res[nm] = cv[pts[key]]
            res[nm + " hi"] = pts[key]
        cells = []
        for nm in ("ORACLE-own", "ORACLE-any", "SCHEMA-id", "SCHEMA-rec", "SCHEMA-rec<=10", "U label-free", "U paper cutoff", "U best F1"):
            tp, pred = res[nm]
            p, r, f = prf(tp, pred, NT)
            rows.append(dict(detector=det_name, view=view_name, attacker=nm, hi=res.get(nm + " hi", ""), true_pairs=NT, predicted_pairs=pred,
                             true_positive_pairs=tp, precision=round(100 * p, 2) if pred else "", recall=round(100 * r, 2), f1=round(100 * f, 2)))
            cells.append(cell(tp, pred))
        lines.append(f"{det_name:30s} {view_name:22s} | " + " | ".join(cells))
        print(det_name, view_name, "done", flush=True)

    do("none", "Full", [P.render(t, "full") for t in corpus], with_u=False)
    for det, det_name in L2.DET.items():
        for st, st_name in L2.STYLES:
            do(det_name, st_name, [L2.render(t, det, st) for t in corpus])
        lines.append("")
    do("none", "Field hash (trace key)", [P.render(t, "field_hash") for t in corpus], with_u=False)
    do("none", "Field hash (global key)", [L2.field_hash_global(t) for t in corpus], with_u=False)
    do("none", "Metadata only", [P.render(t, "metadata_only") for t in corpus], with_u=False)
    lines += ["", "Notes",
              "  Full / field-hash / metadata rows: the 'U' columns are the surface attacker S (there are no tokens to canonicalize).",
              "  ORACLE is defined on readable identifier strings, so it is 0 by construction for hashed views; the global-key rows are",
              "  covered by SCHEMA (the hash is the join key).",
              "  ORACLE precision is below 100% on Full because two users can share a name (ORACLE-own) and because a related or wrong",
              "  customer id is another user's id (ORACLE-any)."]
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "linkage_v3_points.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    txt = "\n".join(lines)
    (HERE / "linkage_v3_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
