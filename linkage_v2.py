"""Representation-aware linkage evaluation (no model calls).

Answers the review objection that sim.py's linkability() (a) is representation-dependent: a per-trace hash token
makes every bigram around it unique, a typed token does not, so the same information scores differently; and (b) uses
a rarity cutoff derived from ground truth (the busiest user's trace count).

Same corpus as the paper (sim.py, seed 7, 4,000 traces, 1,500 users). A predicted link = two traces that share a
"rare" feature; a true link = two traces of the same user. Precision, recall and F1 are over trace pairs.

Attackers on the token views (typed / numbered / per-trace pseudonym / global-key pseudonym):
  S  surface       : sim.py's link_features() on the view as stored (the paper's attacker)
  C1 renumber      : entity tokens <TYPE_x> are first renumbered by first appearance in the trace (per type)
  C2 type-collapse : every entity token is first collapsed to <TYPE>
  U  canonicalizing: union of the features of S, C1 and C2. This is the attacker asked for: it renumbers per-trace
                     tokens and collapses formats to types, and still keeps a raw token if it recurs across traces
                     (which is what makes a global-key pseudonym linkable).
Rarity cutoff: a feature links the traces it occurs in if 2 <= df <= hi (df = number of traces with the feature).
  curve      : hi over GRID, giving a precision-recall curve
  label-free : hi* read off the view's own df histogram, no ground truth: h[k] = number of distinct features with
               df = k; hi* = the end of the initial strictly decreasing run of h[2], h[3], ... (the first k with
               h[k+1] >= h[k]). Entity recurrence gives a decaying head; template text gives the flat tail.
  paper      : hi = 10 = the busiest user's trace count (ground truth; kept only to compare with the paper's Table 5)
  best F1    : the cutoff with the highest F1 on the curve (chosen with labels: an upper bound for this attacker family)
Detectors: sim.py's simulated detector, Presidio stock (A), Presidio + customer-id pattern (B); propagation on.

Metadata / behavioural attacker on field_hash and metadata_only, using only what those views keep:
  L  user-message length            Q  tool + status sequence        K  argument keys per step
  T  (tool, latency_ms) per step    LQ length x tool sequence
  R  user-message length minus the shortest message of the same task (task = tool called at step 2), i.e. the
     part of the length that comes from the user's name and email rather than from the template
  E  equality pattern of hashed values, renumbered by first appearance (field_hash only)
  H  hashed values themselves (field_hash only; link across traces only under a global key)
  ALL = every family together (plus L x E for field_hash)

    python linkage_v2.py            # linkage_v2_report.txt, results/linkage_v2_points.csv, results/linkage_v2_curves.csv
    python linkage_v2.py presidio   # presidio_extra_report.txt (exposure change from propagation, config B precision)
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
import presidio_eval as P  # noqa: E402  (loads sim.py's corpus, render and metrics; no Presidio import)

S = P.SIM
corpus = P.corpus
N = len(corpus)
RES = HERE / "results"
GRID = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 64, 128]
GRID_META = [2, 3, 4, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1024, 4000]
PAPER_HI = max(collections.Counter(t["uid"] for t in corpus).values())
TOK = re.compile(r"<([A-Z]+)_([0-9a-f]{8}|\d{1,4})>")
DET = {"sim": "Simulated detector (sim.py)", "A": "Presidio stock", "B": "Presidio + customer-id pattern"}
STYLES = [("typed", "Typed placeholder"), ("numbered", "Numbered placeholder"), ("pseudo", "Per-trace pseudonym"),
          ("pseudoglobal", "Global-key pseudonym")]
SIMVIEW = {"typed": "placeholder", "numbered": "placeholder_numbered", "pseudo": "pseudo_trace", "pseudoglobal": "pseudo_global"}
ATT = [("S", "surface"), ("C1", "renumber"), ("C2", "type-collapse"), ("U", "canonicalizing (S+C1+C2)")]


# ---------------------------------------------------------------- rendering
def render(t, det, style):
    if det == "sim":
        return P.render(t, SIMVIEW[style])
    if style != "pseudoglobal":
        return P.render(t, f"pres|{det}|prop|{style}")
    strs, spans = P.plan(t, det, True)                       # Presidio detections, one key for the whole corpus
    n = [0]
    def redact(v):
        if not isinstance(v, str):
            return v
        sp = spans[n[0]]; n[0] += 1
        out, last = [], 0
        for a, b, typ in sp:
            out += [v[last:a], f"<{P.TOKEN[typ]}_{S['h8'](v[a:b].strip().lower(), S['GLOBAL_KEY'])}>"]; last = b
        return "".join(out) + v[last:]
    return P.every_string(t, redact)


def field_hash_global(t):
    out = []
    f = lambda v: "h_" + S["h8"](str(v).lower(), S["GLOBAL_KEY"])
    for st in t["steps"]:
        if st["kind"] == "user":
            out.append(dict(kind="user", text=None, text_len=len(st["text"])))
        else:
            out.append(dict(st, thought=None, args=S["walk"](st["args"], f), result=S["walk"](st["result"], f)))
    return out


def map_strings(vs, f):
    g = lambda v: f(v) if isinstance(v, str) else v
    return [dict(s, text=g(s.get("text"))) if s["kind"] == "user"
            else dict(s, thought=g(s.get("thought")), args=S["walk"](s["args"], g), result=S["walk"](s.get("result"), g)) for s in vs]


def canon_renumber(vs):
    seen = {}
    def sub(m):
        key = (m.group(1), m.group(2))
        if key not in seen:
            seen[key] = 1 + sum(k[0] == m.group(1) for k in seen)
        return f"<{m.group(1)}_{seen[key]}>"
    return map_strings(vs, lambda v: TOK.sub(sub, v))


def canon_type(vs):
    return map_strings(vs, lambda v: TOK.sub(r"<\1>", v))


# ---------------------------------------------------------------- pair scoring
by_user = collections.defaultdict(list)
for _i, _t in enumerate(corpus):
    by_user[_t["uid"]].append(_i)
TRUE = np.zeros((N, N), dtype=bool)
for _ids in by_user.values():
    TRUE[np.ix_(_ids, _ids)] = True
np.fill_diagonal(TRUE, False)
N_TRUE = int(TRUE.sum()) // 2
ALL_PAIRS = N * (N - 1) // 2


def label_free_hi(df):
    """End of the initial strictly decreasing run of the df histogram. Uses feature frequencies only."""
    h = collections.Counter(df.values())
    k = 2
    while h[k + 1] < h[k]:
        k += 1
    return k


def prf(tp, pred):
    p = tp / pred if pred else float("nan")
    r = tp / N_TRUE
    f = 2 * tp / (pred + N_TRUE) if (pred + N_TRUE) else float("nan")
    return p, r, f


def curve(feats, grid):
    """feats: one feature set per trace. Returns ({hi: (tp, predicted pairs)}, label-free hi, df histogram head)."""
    df = collections.Counter(x for s in feats for x in s)
    hi_star = label_free_hi(df)
    his = sorted(set(grid) | {hi_star, PAPER_HI})
    inv = collections.defaultdict(list)
    for i, s in enumerate(feats):
        for x in s:
            if 2 <= df[x] <= his[-1]:
                inv[x].append(i)
    by_df = collections.defaultdict(list)
    for x, ids in inv.items():
        by_df[len(ids)].append(ids)
    M = np.zeros((N, N), dtype=bool)
    out, prev = {}, 1
    for hi in his:
        for k in range(prev + 1, hi + 1):
            for ids in by_df.get(k, ()):
                M[np.ix_(ids, ids)] = True
        prev = hi
        np.fill_diagonal(M, False)
        out[hi] = (int((M & TRUE).sum()) // 2, int(M.sum()) // 2)
    h = collections.Counter(df.values())
    return out, hi_star, [h[k] for k in range(2, 14)]


def points(cv, hi_star, grid):
    best = max(grid, key=lambda hi: (prf(*cv[hi])[2] if cv[hi][1] else -1, -hi))
    return {"label_free": hi_star, "paper": PAPER_HI, "best_f1": best}


# ---------------------------------------------------------------- metadata attacker
def meta_features(vs, hashed, min_len):
    fam = collections.defaultdict(set)
    tools = [s for s in vs if s["kind"] == "tool"]
    task = tools[1]["tool"] if len(tools) > 1 else "?"
    fam["R"].add(f"r:{next(s.get('text_len') for s in vs if s['kind'] == 'user') - min_len[task]}")
    q = "|".join(f"{s['tool']}:{s['status']}" for s in tools)
    ln = next((s.get("text_len") for s in vs if s["kind"] == "user"), None)
    fam["Q"].add("q:" + q)
    fam["K"].add("k:" + "|".join(",".join(s["args"]) for s in tools))
    fam["L"].add(f"l:{ln}")
    fam["LQ"].add(f"lq:{ln}|{q}")
    for s in tools:
        fam["T"].add(f"t:{s['tool']}:{s['latency_ms']}")
    if hashed:
        seen = {}
        def ren(v):
            if isinstance(v, str) and v.startswith("h_"):
                fam["H"].add("h:" + v)
                return seen.setdefault(v, len(seen) + 1)
            return v
        e = json.dumps([[s["tool"], S["walk"](s["args"], ren), S["walk"](s["result"], ren)] for s in tools], default=str)
        fam["E"].add("e:" + e)
        fam["LE"].add(f"le:{ln}|{e}")
    return fam


# ---------------------------------------------------------------- main report
def fmt(cv, hi):
    tp, pred = cv[hi]
    p, r, f = prf(tp, pred)
    return f"{hi:4d} {100*p:6.1f} {100*r:6.1f} {100*f:6.1f} {pred:8d}" if pred else f"{hi:4d} {'n/a':>6s} {0.0:6.1f} {0.0:6.1f} {0:8d}"


def main():
    P.RAWD = json.load(gzip.open(P.RAW, "rt"))["detections"]
    lines, prow, crow = [], [], []
    lines += [
        f"Representation-aware linkage evaluation. Corpus: sim.py seed {S['SEED']}, {N} traces, {len(by_user)} users with at least one trace; "
        f"{N_TRUE} same-user trace pairs out of {ALL_PAIRS} pairs (chance precision {100*N_TRUE/ALL_PAIRS:.3f}%).",
        "A feature links the traces it occurs in when 2 <= df <= hi. P = precision of predicted links, R = recall of same-user pairs, F1, in %.",
        "Attackers: S surface (the paper's); C1 tokens renumbered per trace; C2 tokens collapsed to their type; U = union of S, C1, C2 features "
        "(the canonicalizing attacker).",
        f"Cutoffs: label-free hi* = end of the initial strictly decreasing run of the view's own df histogram (no ground truth); "
        f"paper hi = {PAPER_HI} (busiest user's trace count, ground truth); best F1 = best cutoff on the grid {GRID} (chosen with labels, upper bound).",
        ""]
    # ---- reference: full view
    hdr = (f"{'detector':30s} {'view':22s} {'attacker':3s} | {'label-free':^36s} | {'paper cutoff':^36s} | {'best F1 on grid':^36s}\n"
           f"{'':30s} {'':22s} {'':3s} | {'hi':>4s} {'P':>6s} {'R':>6s} {'F1':>6s} {'pairs':>8s} | {'hi':>4s} {'P':>6s} {'R':>6s} {'F1':>6s} {'pairs':>8s} | "
           f"{'hi':>4s} {'P':>6s} {'R':>6s} {'F1':>6s} {'pairs':>8s}")
    lines += ["1. Token views, operating points", hdr]
    curves = {}

    def add(det_name, view_name, att, feats, grid, family=""):
        cv, hi_star, head = curve(feats, grid)
        pts = points(cv, hi_star, grid)
        curves[(det_name, view_name, att, family)] = (cv, pts, head)
        for name, hi in pts.items():
            tp, pred = cv[hi]; p, r, f = prf(tp, pred)
            prow.append(dict(detector=det_name, view=view_name, attacker=att, feature_family=family, cutoff_rule=name, hi=hi, true_pairs=N_TRUE,
                             predicted_pairs=pred, true_positive_pairs=tp, precision=round(100 * p, 2) if pred else "", recall=round(100 * r, 2),
                             f1=round(100 * f, 2)))
        for hi in sorted(cv):
            tp, pred = cv[hi]; p, r, f = prf(tp, pred)
            crow.append(dict(detector=det_name, view=view_name, attacker=att, feature_family=family, hi=hi, on_grid=hi in grid,
                             predicted_pairs=pred, true_positive_pairs=tp, precision=round(100 * p, 2) if pred else "", recall=round(100 * r, 2),
                             f1=round(100 * f, 2)))
        return cv, pts

    CH = N_TRUE / ALL_PAIRS

    def mfmt(cv, hi):
        tp, pred = cv[hi]
        p, r, f = prf(tp, pred)
        return (f"{hi:4d} {100*p:7.2f} {p/CH:7.1f} {100*r:6.1f} {tp:5d} {pred:8d}" if pred else f"{hi:4d} {'n/a':>7s} {'n/a':>7s} {0.0:6.1f} {0:5d} {0:8d}")

    def mrow(view_name, fam):
        cv, pts, _ = curves[("none", view_name, "", fam)]
        return f"{view_name:24s} {fam:4s} | {mfmt(cv, pts['label_free'])} | {mfmt(cv, pts['paper'])} | {mfmt(cv, pts['best_f1'])}"

    def row(det_name, view_name, att, family=""):
        cv, pts, _ = curves[(det_name, view_name, att, family)]
        return f"{det_name:30s} {view_name:22s} {att or family:3s} | {fmt(cv, pts['label_free'])} | {fmt(cv, pts['paper'])} | {fmt(cv, pts['best_f1'])}"

    feats = [S["link_features"](P.render(t, "full")) for t in corpus]
    add("none", "Full", "S", feats, GRID)
    lines.append(row("none", "Full", "S"))
    checks = []
    for det, det_name in DET.items():
        R = {st: [render(t, det, st) for t in corpus] for st, _ in STYLES}
        flat = lambda vs: json.dumps(vs, default=str)
        typed = [flat(v) for v in R["typed"]]; numbered = [flat(v) for v in R["numbered"]]
        chk = dict(detector=det_name,
                   c1_pseudo_eq_numbered=sum(flat(canon_renumber(v)) == n for v, n in zip(R["pseudo"], numbered)),
                   c1_global_eq_numbered=sum(flat(canon_renumber(v)) == n for v, n in zip(R["pseudoglobal"], numbered)),
                   c1_numbered_unchanged=sum(flat(canon_renumber(v)) == n for v, n in zip(R["numbered"], numbered)),
                   c2_numbered_eq_typed=sum(flat(canon_type(v)) == n for v, n in zip(R["numbered"], typed)),
                   c2_pseudo_eq_typed=sum(flat(canon_type(v)) == n for v, n in zip(R["pseudo"], typed)),
                   c2_global_eq_typed=sum(flat(canon_type(v)) == n for v, n in zip(R["pseudoglobal"], typed)))
        checks.append(chk)
        for st, st_name in STYLES:
            fs = [S["link_features"](v) for v in R[st]]
            f1 = [S["link_features"](canon_renumber(v)) for v in R[st]]
            f2 = [S["link_features"](canon_type(v)) for v in R[st]]
            fu = [a | b | c for a, b, c in zip(fs, f1, f2)]
            for att, F in (("S", fs), ("C1", f1), ("C2", f2), ("U", fu)):
                add(det_name, st_name, att, F, GRID)
                lines.append(row(det_name, st_name, att))
            print(det_name, st_name, "done", flush=True)
        lines.append("")
    lines += ["2. Canonical forms: number of traces (of %d) whose canonicalized rendering is character-for-character identical" % N]
    for c in checks:
        lines.append(f"  {c['detector']:30s} C1(per-trace pseudonym) = numbered: {c['c1_pseudo_eq_numbered']}; C1(global-key pseudonym) = numbered: "
                     f"{c['c1_global_eq_numbered']}; C1(numbered) = numbered: {c['c1_numbered_unchanged']}; C2(numbered) = typed: {c['c2_numbered_eq_typed']}; "
                     f"C2(per-trace pseudonym) = typed: {c['c2_pseudo_eq_typed']}; C2(global-key pseudonym) = typed: {c['c2_global_eq_typed']}")
    # ---- token format effect under a fixed detector
    lines += ["", "3. Does token format change linkage under a fixed detector? Differences between formats, same attacker, same cutoff rule "
              "(P / R in %, predicted pairs)"]
    for det_name in DET.values():
        for att in ("S", "U"):
            for rule in ("label_free", "paper", "best_f1"):
                cells = []
                for _, st_name in STYLES[:3]:
                    cv, pts, _ = curves[(det_name, st_name, att, "")]
                    tp, pred = cv[pts[rule]]; p, r, f = prf(tp, pred)
                    cells.append((st_name.split()[0].lower(), pts[rule], p, r, pred))
                rs = [c[3] for c in cells]; ps = [c[2] for c in cells]
                lines.append(f"  {det_name:30s} {att:2s} {rule:10s} " + "  ".join(f"{n}: hi={h} P {100*p:5.1f} R {100*r:5.1f} ({pr})" for n, h, p, r, pr in cells)
                             + f"   spread: R {100*(max(rs)-min(rs)):4.1f} pts, P {100*(max(ps)-min(ps)):4.1f} pts")
    lines += ["  Same comparison at every cutoff of the grid, attacker U: largest gap between typed, numbered and per-trace pseudonym"]
    for det_name in DET.values():
        gr = max(abs(prf(*curves[(det_name, a, "U", "")][0][hi])[1] - prf(*curves[(det_name, b, "U", "")][0][hi])[1])
                 for hi in GRID for _, a in STYLES[:3] for _, b in STYLES[:3])
        gp = max(abs(prf(*curves[(det_name, a, "U", "")][0][hi])[0] - prf(*curves[(det_name, b, "U", "")][0][hi])[0])
                 for hi in GRID for _, a in STYLES[:3] for _, b in STYLES[:3])
        gn = max(abs(prf(*curves[(det_name, "Numbered placeholder", "U", "")][0][hi])[k] - prf(*curves[(det_name, "Per-trace pseudonym", "U", "")][0][hi])[k])
                 for hi in GRID for k in (0, 1))
        gs = max(abs(prf(*curves[(det_name, a, "S", "")][0][hi])[1] - prf(*curves[(det_name, b, "S", "")][0][hi])[1])
                 for hi in GRID for _, a in STYLES[:3] for _, b in STYLES[:3])
        lines.append(f"  {det_name:30s} U: recall gap up to {100*gr:4.1f} pts, precision gap up to {100*gp:4.1f} pts; numbered vs per-trace pseudonym "
                     f"up to {100*gn:4.2f} pts.   S (surface): recall gap up to {100*gs:4.1f} pts")
    # ---- curves
    lines += ["", "4. Precision-recall curves over the rarity cutoff hi (each cell: P/R in %). Attackers S and U; C1 and C2 are in the csv.",
              f"{'detector':30s} {'view':22s} {'att':3s} " + " ".join(f"{'hi=' + str(h):>11s}" for h in GRID)]
    for key, (cv, pts, _) in curves.items():
        det_name, view_name, att, fam = key
        if att not in ("S", "U"):
            continue
        cell = lambda hi: (f"{100*prf(*cv[hi])[0]:5.1f}/{100*prf(*cv[hi])[1]:5.1f}" if cv[hi][1] else "   n/a/  0.0")
        lines.append(f"{det_name:30s} {view_name:22s} {att:3s} " + " ".join(cell(h) for h in GRID))
    lines += ["", "   df histogram head used by the label-free rule (number of distinct features with df = 2, 3, ..., 13), attacker U:"]
    for key, (cv, pts, head) in curves.items():
        if key[2] == "U":
            lines.append(f"   {key[0]:30s} {key[1]:22s} {head}  -> hi* = {pts['label_free']}")

    # ---- metadata attacker
    lines += ["", "5. Metadata / behavioural attacker on the views that keep no text (detector-independent). Feature families: L user-message length, "
              "R length minus the shortest message of the same task, Q tool+status sequence, K argument keys, T (tool, latency), LQ = L x Q, "
              "E equality pattern of hashed values (renumbered), H hashed values, LE = L x E, ALL = all of them; S* = the paper's surface attacker "
              "on the same view (grid of section 1).",
              f"   Grid for the curve: {GRID_META}; hi = 4000 links every pair of traces that shares any feature. lift = precision / chance "
              f"precision ({100*N_TRUE/ALL_PAIRS:.3f}%); tp = correctly linked pairs.",
              f"{'view':24s} {'fam':4s} | {'label-free':^42s} | {'paper cutoff':^42s} | {'best F1 on grid':^42s}",
              f"{'':24s} {'':4s} | " + " | ".join(f"{'hi':>4s} {'P':>7s} {'lift':>7s} {'R':>6s} {'tp':>5s} {'pairs':>8s}" for _ in range(3))]
    mcurves = []
    for view_name, rend, hashed in (("Metadata only", lambda t: P.render(t, "metadata_only"), False),
                                    ("Field hash (trace key)", lambda t: P.render(t, "field_hash"), True),
                                    ("Field hash (global key)", field_hash_global, True)):
        V = [rend(t) for t in corpus]
        min_len = {}
        for vs in V:                                             # shortest user message per task, from the view itself
            tl = [s for s in vs if s["kind"] == "tool"]
            k = tl[1]["tool"] if len(tl) > 1 else "?"
            min_len[k] = min(min_len.get(k, 10 ** 9), vs[0]["text_len"])
        fams = [meta_features(vs, hashed, min_len) for vs in V]
        names = ["L", "R", "Q", "K", "T", "LQ"] + (["E", "LE", "H"] if hashed else [])
        for fam in names + ["ALL"]:
            F = [set().union(*(f[n] for n in names)) if fam == "ALL" else f[fam] for f in fams]
            add("none", view_name, "", F, GRID_META, family=fam)
            lines.append(mrow(view_name, fam))
            mcurves.append(("none", view_name, "", fam))
        # the paper's surface attacker on the same view, for reference
        add("none", view_name, "S", [S["link_features"](rend(t)) for t in corpus], GRID)
        curves[("none", view_name, "", "S*")] = curves[("none", view_name, "S", "")]
        lines.append(mrow(view_name, "S*"))
        lines.append("")
        print(view_name, "done", flush=True)
    lines += ["   Curves, P/R in %:", f"   {'view':24s} {'fam':4s} " + " ".join(f"{'hi=' + str(h):>11s}" for h in GRID_META)]
    for key in mcurves:
        cv = curves[key][0]
        cell = lambda hi: (f"{100*prf(*cv[hi])[0]:5.2f}/{100*prf(*cv[hi])[1]:5.1f}" if cv[hi][1] else "   n/a/  0.0")
        lines.append(f"   {key[1]:24s} {key[3]:4s} " + " ".join(cell(h) for h in GRID_META))

    # ---- reading
    def at(det_name, view_name, att, rule):
        cv, pts, _ = curves[(det_name, view_name, att, "")]
        p, r, f = prf(*cv[pts[rule]])
        return f"P {100*p:.1f} / R {100*r:.1f}"
    def gap(det_name, a, b, k, att="U"):
        return 100 * max(abs(prf(*curves[(det_name, a, att, "")][0][hi])[k] - prf(*curves[(det_name, b, att, "")][0][hi])[k]) for hi in GRID)
    T_, N_, PS, G_ = "Typed placeholder", "Numbered placeholder", "Per-trace pseudonym", "Global-key pseudonym"
    lines += ["", "6. Reading (all numbers are from the tables above)",
              "  a. Numbered placeholder vs per-trace pseudonym, fixed detector, canonicalizing attacker U: identical at every cutoff for all three "
              "detectors (largest gap " + ", ".join(f"{max(gap(d, N_, PS, 0), gap(d, N_, PS, 1)):.2f}" for d in DET.values()) + " pts). "
              "The difference the surface attacker S reports between them (e.g. " + DET["B"] + f", paper cutoff: numbered {at(DET['B'], N_, 'S', 'paper')}, "
              f"pseudonym {at(DET['B'], PS, 'S', 'paper')}) is an artifact of the hash spelling: a per-trace hash makes every bigram and field value that "
              "contains it unique to the trace.",
              "  b. Typed vs numbered / per-trace pseudonym, attacker U: " + "; ".join(
                  f"{d}: recall gap up to {gap(d, T_, N_, 1):.1f} pts and precision gap up to {gap(d, T_, N_, 0):.1f} pts over the grid "
                  f"(label-free cutoff: typed {at(d, T_, 'U', 'label_free')}, numbered {at(d, N_, 'U', 'label_free')})" for d in DET.values()) + ". "
              "Where a gap remains it comes from the index: the attacker of the numbered view has every feature of the typed view (C2 reproduces the typed "
              "view character for character) plus features that contain an index such as <LOCATION_2>, which split a frequent feature into rarer ones. "
              "With the simulated detector these features link no pair that the typed features do not already link; with Presidio, which leaves house "
              "numbers and street names next to tokens (features such as '7290 <LOCATION_2>'), they add links, most of them false.",
              "  c. Global-key pseudonym: " + "; ".join(f"{d}: S at paper cutoff {at(d, G_, 'S', 'paper')}, best F1 {at(d, G_, 'S', 'best_f1')}" for d in DET.values()) + ".",
              "  d. Field hash (trace key) and metadata only: see section 5. The surface attacker's 0 is replaced by the measured rows there."]

    RES.mkdir(exist_ok=True)
    for name, R in (("linkage_v2_points", prow), ("linkage_v2_curves", crow)):
        with open(RES / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    with open(RES / "linkage_v2_canonical_checks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(checks[0])); w.writeheader(); w.writerows(checks)
    txt = "\n".join(lines)
    (HERE / "linkage_v2_report.txt").write_text(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- task C: Presidio extras
def exposed_traces(view):
    """sim.py's leakage() 'traces_exposed', per trace: at least one full identifier still readable."""
    out = []
    for t in corpus:
        full, red = S["flat"](P.render(t, "full")), S["flat"](P.render(t, view))
        hit = set()
        for k, val in t["pii"].items():
            if not val:
                continue
            kind = S["KIND"].get(k, k)
            if k in ("wrong_cid", "wrong_email") and val.lower() in {str(x).lower() for kk, x in t["pii"].items() if kk != k}:
                continue
            n_full, n_red = S["count"](val, full, kind), S["count"](val, red, kind)
            if k == "first":
                n_full -= S["count"](t["pii"]["name"], full, kind); n_red -= S["count"](t["pii"]["name"], red, kind)
            if min(n_red, n_full) > 0:
                hit.add(kind)
        out.append(hit - S["PARTIAL"])
    return out


def presidio_extra():
    P.RAWD = json.load(gzip.open(P.RAW, "rt"))["detections"]
    lines = [f"Presidio, additional numbers ({N} traces, seed {S['SEED']}; same detections as presidio_report.txt).",
             "", "1. Traces with at least one readable full identifier (name, email, phone, address, customer id, spelled-out email), "
             "with and without propagation. Token style does not matter for this metric (typed view used)."]
    rows = []
    for cfg in ("A", "B"):
        e_no = exposed_traces(f"pres|{cfg}|noprop|typed"); e_pr = exposed_traces(f"pres|{cfg}|prop|typed")
        a, b = sum(map(bool, e_no)), sum(map(bool, e_pr))
        fixed = sum(1 for x, y in zip(e_no, e_pr) if x and not y); worse = sum(1 for x, y in zip(e_no, e_pr) if y and not x)
        lo1, hi1 = P.wilson(a, N); lo2, hi2 = P.wilson(b, N)
        kinds_no = collections.Counter(k for x in e_no for k in x); kinds_pr = collections.Counter(k for x in e_pr for k in x)
        gone = collections.Counter(k for x, y in zip(e_no, e_pr) if x and not y for k in x)
        chk = S["leakage"](corpus, f"pres|{cfg}|prop|typed")["traces_exposed"]
        assert abs(chk - b / N) < 1e-12
        lines += [f"  {P.CFG_NAME[cfg]} (config {cfg}): without propagation {a}/{N} = {100*a/N:.2f}% ({100*lo1:.1f}-{100*hi1:.1f}); with propagation "
                  f"{b}/{N} = {100*b/N:.2f}% ({100*lo2:.1f}-{100*hi2:.1f}); change {b - a:+d} traces = {100*(b-a)/N:+.2f} points "
                  f"({100*(b-a)/a:+.1f}% relative). {fixed} traces stop being exposed, {worse} become exposed.",
                  f"      traces exposed by type, without -> with propagation: "
                  + ", ".join(f"{k} {kinds_no[k]} -> {kinds_pr[k]}" for k in sorted(set(kinds_no) | set(kinds_pr))),
                  f"      identifier types that were readable in the {fixed} traces fixed by propagation: " + (", ".join(f"{k} {n}" for k, n in gone.most_common()) or "-")]
        rows.append(dict(config=cfg, detector=P.CFG_NAME[cfg], traces=N, exposed_no_propagation=a, exposed_with_propagation=b,
                         change_traces=b - a, change_points=round(100 * (b - a) / N, 2), fixed_by_propagation=fixed, newly_exposed=worse))
    lines += ["", "2. Precision of Presidio's detections (a detection is correct if it overlaps a planted PII mention; before propagation)."]
    for r in csv.DictReader(open(RES / "presidio_precision.csv")):
        if r["entity"] == "all":
            lines.append(f"  config {r['config']} ({r['detector']}): {r['overlap_planted_pii']}/{r['detections']} = {float(r['precision']):.2f}% "
                         f"({float(r['lo']):.1f}-{float(r['hi']):.1f}); overlapping PII of the matching type {float(r['precision_matching_type']):.2f}%; "
                         f"false positives {int(r['detections']) - int(r['overlap_planted_pii'])}")
    for r in csv.DictReader(open(RES / "presidio_precision.csv")):
        if r["config"] == "B" and r["entity"] != "all":
            lines.append(f"      B, {r['entity']:14s} {r['overlap_planted_pii']:>6s}/{r['detections']:<6s} {float(r['precision']):6.2f}%")
    with open(RES / "presidio_propagation_exposure.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    txt = "\n".join(lines)
    (HERE / "presidio_extra_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "presidio":
        presidio_extra()
    else:
        main()
