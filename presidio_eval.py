"""Real entity detector check: Microsoft Presidio instead of sim.py's simulated detector.

sim.py assumes the detector's miss rates (10% of names, 15% of addresses, 5% per mention of an email, phone or
customer id). Here Presidio (presidio-analyzer, spaCy en_core_web_lg) scans every string of the same 4,000 synthetic
traces (seed 7). The corpus has ground-truth planted PII, so recall and precision can be measured, and the token views
(typed, numbered, per-trace pseudonym) are re-rendered from Presidio's detections and scored with the same probe and
the same privacy metrics as the notebook.

Two detector configurations:
  A  "stock"   : Presidio's built-in PERSON, EMAIL_ADDRESS, PHONE_NUMBER, LOCATION recognizers only
  B  "stock+id": A plus a one-line pattern recognizer for the customer id (CUST-<digits>), which a deployment that
                 knows its own id format would add
Each string leaf of a trace (user text, thought, every argument and result value) is analysed on its own, as a
redaction layer in a tracing SDK would do. Propagation as in sim.py: a string caught once in a trace is tokenised at
every occurrence in that trace (case-insensitive, whole-token match). The "noprop" rows switch that off.

    python presidio_eval.py detect      # Presidio pass, cached in results/presidio_raw_detections.json.gz
    python presidio_eval.py score [--splits 5]
Outputs: presidio_report.txt, results/presidio_detection_recall.csv, results/presidio_precision.csv,
         results/presidio_views.csv, results/presidio_false_positives.csv
"""
import argparse
import collections
import contextlib
import gzip
import io
import json
import math
import pathlib
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
RAW = RES / "presidio_raw_detections.json.gz"
SPACY_MODEL = "en_core_web_lg"

# ---------------------------------------------------------------- sim.py: corpus, render, metrics, probe (no top-level runs)
_src = (HERE / "sim.py").read_text()
_a = _src.index("priv = []")
_b = _src.index("# %% [markdown]\n# ## 4. Diagnoser")
_c = _src.index("# %% [markdown]\n# ## 5. Run every view")
SIM = {"__name__": "sim"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(_src[:_a] + _src[_b:_c], SIM)
corpus = SIM["corpus"]
every_string = SIM["every_string"]

ENT = {"A": ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION"],
       "B": ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION", "CUSTOMER_ID"]}
CFG_NAME = {"A": "Presidio stock", "B": "Presidio + customer-id pattern"}
TOKEN = {"PERSON": "NAME", "EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE", "LOCATION": "LOCATION", "CUSTOMER_ID": "ID"}
RIGHT_TYPE = {"name": "PERSON", "name_first": "PERSON", "email": "EMAIL_ADDRESS", "phone": "PHONE_NUMBER",
              "address": "LOCATION", "cid": "CUSTOMER_ID"}
GT_KIND = {"name": "name", "first": "name_first", "email": "email", "wrong_email": "email", "email_spelled_out": "email_spelled_out",
           "phone": "phone", "phone_last4": "phone_last4", "address": "address", "new_address": "address",
           "cid": "cid", "related_cid": "cid", "wrong_cid": "cid"}
TYPES = ["name", "name_first", "email", "phone", "address", "cid", "email_spelled_out", "phone_last4"]
ASSUMED_MISS = {"name": 0.10, "name_first": 0.10, "email": 0.05, "phone": 0.05, "address": 0.15, "cid": 0.05}


def trace_strings(t):
    out = []
    def f(v):
        if isinstance(v, str):
            out.append(v)
        return v
    every_string(t, f)
    return out


# ---------------------------------------------------------------- detection pass
_an = None


def _init():
    global _an
    import logging
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                               "models": [{"lang_code": "en", "model_name": SPACY_MODEL}]}).create_engine()
    _an = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    _an.registry.add_recognizer(PatternRecognizer(supported_entity="CUSTOMER_ID", patterns=[Pattern("customer_id", r"\bCUST-\d+\b", 0.9)]))


def _analyze(chunk):
    out = {}
    for s in chunk:
        out[s] = [[r.entity_type, r.start, r.end, round(float(r.score), 3)] for r in _an.analyze(s, language="en")]
    return out


def detect(workers):
    import multiprocessing as mp
    RES.mkdir(exist_ok=True)
    uniq = sorted({s for t in corpus for s in trace_strings(t)})
    print(len(uniq), "unique strings in", len(corpus), "traces", flush=True)
    chunks = [uniq[i:i + 500] for i in range(0, len(uniq), 500)]
    raw, t0 = {}, time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        for i, d in enumerate(pool.imap_unordered(_analyze, chunks), 1):
            raw.update(d)
            if i % 20 == 0:
                print(f"  {i}/{len(chunks)} chunks, {time.time() - t0:.0f}s", flush=True)
    import presidio_analyzer, spacy
    meta = dict(presidio_analyzer=getattr(presidio_analyzer, "__version__", "2.2.366"), spacy=spacy.__version__, model=SPACY_MODEL,
                n_strings=len(uniq), seconds=round(time.time() - t0))
    with gzip.open(RAW, "wt") as fh:
        json.dump({"meta": meta, "detections": raw}, fh)
    print("wrote", RAW, meta)


# ---------------------------------------------------------------- spans, rendering
RAWD = {}
_plan = {}


def direct_spans(s, cfg):
    """Presidio results on one string for a configuration, overlaps resolved (higher score, then longer span, wins)."""
    R = [r for r in RAWD.get(s, ()) if r[0] in ENT[cfg]]
    R.sort(key=lambda r: (-r[3], -(r[2] - r[1]), r[1]))
    keep = []
    for typ, a, b, _ in R:
        if all(b <= x[0] or a >= x[1] for x in keep):
            keep.append((a, b, typ))
    return sorted(keep)


def plan(t, cfg, prop):
    """Per string of the trace: the redacted spans [(start, end, entity type)]."""
    key = (t["tid"], cfg, prop)
    if key in _plan:
        return _plan[key]
    strs = trace_strings(t)
    direct = [direct_spans(s, cfg) for s in strs]
    out = direct
    if prop:
        caught = {}
        for s, sp in zip(strs, direct):
            for a, b, typ in sp:
                x = s[a:b].strip().lower()
                if len(x) >= 3:
                    caught.setdefault(x, typ)
        if caught:
            pat = re.compile("|".join(r"(?<!\w)" + re.escape(x) + r"(?!\w)" for x in sorted(caught, key=len, reverse=True)), re.I)
            out = []
            for s, sp in zip(strs, direct):
                allsp = list(sp) + [(m.start(), m.end(), caught[m.group(0).lower()]) for m in pat.finditer(s)]
                allsp.sort(key=lambda x: (x[0], -(x[1] - x[0])))
                merged = []
                for a, b, typ in allsp:                       # merge overlaps; the longer piece names the type
                    if merged and a < merged[-1][1]:
                        pa, pb, pt = merged[-1]
                        merged[-1] = (pa, max(pb, b), pt if (pb - pa) >= (b - a) else typ)
                    else:
                        merged.append((a, b, typ))
                out.append(merged)
    _plan[key] = (strs, out)
    return _plan[key]


_orig_render = SIM["render"]


def render(t, view):
    """Views named 'pres|<cfg>|<prop|noprop>|<typed|numbered|pseudo>' use Presidio; every other view is sim.py's."""
    if not view.startswith("pres|"):
        return _orig_render(t, view)
    _, cfg, prop, style = view.split("|")
    strs, spans = plan(t, cfg, prop == "prop")
    reg, n, key = {}, [0], SIM["trace_key"](t["tid"])
    def tok(typ, val):
        kind, canon = TOKEN[typ], val.strip().lower()
        if style == "typed":
            return f"<{kind}>"
        if style == "numbered":
            if (kind, canon) not in reg:
                reg[(kind, canon)] = 1 + sum(k[0] == kind for k in reg)
            return f"<{kind}_{reg[(kind, canon)]}>"
        return f"<{kind}_{SIM['h8'](canon, key)}>"
    def redact(v):
        if not isinstance(v, str):
            return v
        sp = spans[n[0]]; n[0] += 1
        out, last = [], 0
        for a, b, typ in sp:
            out += [v[last:a], tok(typ, v[a:b])]; last = b
        return "".join(out) + v[last:]
    return every_string(t, redact)


SIM["render"] = render    # leakage(), linkability() and build_matrix() look render up in the sim namespace


# ---------------------------------------------------------------- ground truth mentions
def gt_mentions(t):
    """Planted PII mentions: (string index, start, end, type). A bare first name is counted only outside the full name."""
    strs = trace_strings(t)
    out, seen = [], set()
    p = t["pii"]
    order = ["name", "email", "wrong_email", "email_spelled_out", "phone", "address", "new_address", "cid", "related_cid", "wrong_cid",
             "first", "phone_last4"]
    for k in order:
        val = p.get(k)
        if not val:
            continue
        kind = GT_KIND[k]
        flags = re.I if kind in ("email", "cid", "phone") else 0
        rx = re.compile(r"(?<![\w.])" + re.escape(val) + r"(?![\w@])", flags)
        for i, s in enumerate(strs):
            for m in rx.finditer(s):
                a, b = m.span()
                if k == "phone_last4":
                    a = b - 4
                if (i, a, b) in seen:
                    continue
                if k == "first" and any(i == j and a >= x and b <= y for j, x, y, _ in out):
                    continue                                   # inside a full-name mention
                seen.add((i, a, b)); out.append((i, a, b, kind))
    return out


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def coverage(a, b, sp):
    """(fully covered, partly covered, fully covered by one span of type X -> X) for the mention [a, b)."""
    cov = sum(max(0, min(b, y) - max(a, x)) for x, y, _ in sp)
    one = next((typ for x, y, typ in sp if x <= a and y >= b), None)
    return cov >= b - a, cov > 0, one


def detection_tables():
    rec_rows, prec_rows, fp_rows, lines = [], [], [], []
    for cfg in ("A", "B"):
        M = collections.defaultdict(lambda: collections.Counter())     # type -> counters
        per_trace = collections.defaultdict(lambda: collections.Counter())
        det = collections.Counter(); tp = collections.Counter(); tp_type = collections.Counter(); fps = collections.Counter()
        for t in corpus:
            gt = gt_mentions(t)
            strs, d = plan(t, cfg, False)
            _, pr = plan(t, cfg, True)
            by_type = collections.defaultdict(list)
            for i, a, b, kind in gt:
                f, part, one = coverage(a, b, d[i])
                f2, part2, _ = coverage(a, b, pr[i])
                c = M[kind]
                c["n"] += 1; c["full"] += f; c["partial"] += part; c["right_type"] += (kind in RIGHT_TYPE and one == RIGHT_TYPE[kind]); c["full_prop"] += f2
                c["partial_prop"] += part2
                by_type[kind].append((f, f2))
            for kind, L in by_type.items():
                c = per_trace[kind]
                c["n"] += 1; c["all"] += all(f for f, _ in L); c["any"] += any(f for f, _ in L); c["all_prop"] += all(f2 for _, f2 in L)
            g_by = collections.defaultdict(list)
            for i, a, b, kind in gt:
                g_by[i].append((a, b, kind))
            for i, sp in enumerate(d):
                for a, b, typ in sp:
                    det[typ] += 1
                    ov = [k for x, y, k in g_by[i] if a < y and b > x]
                    tp[typ] += bool(ov)
                    tp_type[typ] += any(RIGHT_TYPE.get(k) == typ for k in ov)
                    if not ov:
                        fps[(typ, re.sub(r"\d", "9", strs[i][a:b]))] += 1
        lines.append(f"\n--- {CFG_NAME[cfg]} (config {cfg}): recall on planted PII, {len(corpus)} traces")
        lines.append(f"{'type':18s} {'mentions':>8s}  {'full span caught':>24s}  {'any part':>8s}  {'right type':>10s}  "
                     f"{'after propagation':>17s}  | traces: {'n':>5s} {'all mentions caught':>20s} {'any':>6s} {'all, after prop.':>17s}  sim. assumes")
        for kind in TYPES:
            c, p = M[kind], per_trace[kind]
            if not c["n"]:
                continue
            lo, hi = wilson(c["full"], c["n"])
            ass = f"{100 * (1 - ASSUMED_MISS[kind]):.0f}%" if kind in ASSUMED_MISS else "never caught"
            lines.append(f"{kind:18s} {c['n']:8d}  {100*c['full']/c['n']:6.1f}% ({100*lo:4.1f}-{100*hi:5.1f})      {100*c['partial']/c['n']:6.1f}%  "
                         f"{100*c['right_type']/c['n']:9.1f}%  {100*c['full_prop']/c['n']:16.1f}%  |         {p['n']:5d} "
                         f"{100*p['all']/p['n']:19.1f}% {100*p['any']/p['n']:5.1f}% {100*p['all_prop']/p['n']:16.1f}%  {ass}")
            rec_rows.append(dict(config=cfg, detector=CFG_NAME[cfg], pii_type=kind, mentions=c["n"], full_span_recall=round(100 * c["full"] / c["n"], 2),
                                 recall_lo=round(100 * lo, 2), recall_hi=round(100 * hi, 2), any_part_recall=round(100 * c["partial"] / c["n"], 2),
                                 right_type_recall=round(100 * c["right_type"] / c["n"], 2),
                                 full_span_recall_after_propagation=round(100 * c["full_prop"] / c["n"], 2),
                                 any_part_recall_after_propagation=round(100 * c["partial_prop"] / c["n"], 2),
                                 traces_with_type=p["n"], traces_all_mentions_caught=round(100 * p["all"] / p["n"], 2),
                                 traces_any_mention_caught=round(100 * p["any"] / p["n"], 2),
                                 traces_all_caught_after_propagation=round(100 * p["all_prop"] / p["n"], 2),
                                 sim_assumed_recall=round(100 * (1 - ASSUMED_MISS[kind]), 1) if kind in ASSUMED_MISS else 0.0))
        lines.append("precision of Presidio's detections (a detection is correct if it overlaps a planted PII mention):")
        for typ in ENT[cfg]:
            if det[typ]:
                lo, hi = wilson(tp[typ], det[typ])
                lines.append(f"  {typ:14s} {tp[typ]:6d}/{det[typ]:<6d} {100*tp[typ]/det[typ]:5.1f}% ({100*lo:4.1f}-{100*hi:5.1f})   "
                             f"overlapping PII of the matching type: {100*tp_type[typ]/det[typ]:5.1f}%")
                prec_rows.append(dict(config=cfg, detector=CFG_NAME[cfg], entity=typ, detections=det[typ], overlap_planted_pii=tp[typ],
                                      precision=round(100 * tp[typ] / det[typ], 2), lo=round(100 * lo, 2), hi=round(100 * hi, 2),
                                      precision_matching_type=round(100 * tp_type[typ] / det[typ], 2)))
        n, k = sum(det.values()), sum(tp.values()); lo, hi = wilson(k, n)
        lines.append(f"  {'all':14s} {k:6d}/{n:<6d} {100*k/n:5.1f}% ({100*lo:4.1f}-{100*hi:5.1f})")
        prec_rows.append(dict(config=cfg, detector=CFG_NAME[cfg], entity="all", detections=n, overlap_planted_pii=k, precision=round(100 * k / n, 2),
                              lo=round(100 * lo, 2), hi=round(100 * hi, 2), precision_matching_type=round(100 * sum(tp_type.values()) / n, 2)))
        top = fps.most_common(12)
        lines.append("  most frequent false positives (digits shown as 9): " + "; ".join(f"{typ} '{s}' x{c}" for (typ, s), c in top))
        fp_rows += [dict(config=cfg, entity=typ, text_digits_masked=s, count=c) for (typ, s), c in fps.most_common(200)]
    return lines, rec_rows, prec_rows, fp_rows


def address_street_readable(view):
    """Share of planted address mentions whose street part ('7290 River Rd') is still readable; sim's leak_address counts
    only the complete string 'number street, city', so a view that masks just the city scores 0 there."""
    tot = kept = 0
    for t in corpus:
        full, red = SIM["flat"](render(t, "full")), SIM["flat"](render(t, view))
        for k in ("address", "new_address"):
            val = t["pii"].get(k)
            if val:
                street = val.split(",")[0]
                n_full = SIM["count"](street, full, "address"); tot += n_full; kept += min(n_full, SIM["count"](street, red, "address"))
    return kept / tot


def write_csv(path, rows):
    import csv
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def score(n_splits, reuse=False):
    global RAWD
    d = json.load(gzip.open(RAW, "rt"))
    RAWD = d["detections"]
    lines = [f"Presidio as the entity detector on the synthetic corpus ({len(corpus)} traces, seed {SIM['SEED']}).",
             f"presidio-analyzer {d['meta']['presidio_analyzer']}, spaCy {d['meta']['spacy']} {d['meta']['model']}; "
             f"{d['meta']['n_strings']} unique strings analysed one by one.",
             "Recall is per planted mention: 'full span caught' = every character of the mention lies inside Presidio detections "
             "made on that string itself; 'after propagation' also counts mentions tokenised because the same string was caught "
             "elsewhere in the trace. name_first = a bare first name ('Hi Mateo'). email_spelled_out and phone_last4 are never "
             "caught by sim.py's detector."]
    dl, rec_rows, prec_rows, fp_rows = detection_tables()
    lines += dl
    RES.mkdir(exist_ok=True)
    write_csv(RES / "presidio_detection_recall.csv", rec_rows)
    write_csv(RES / "presidio_precision.csv", prec_rows)
    write_csv(RES / "presidio_false_positives.csv", fp_rows)
    print("\n".join(lines), flush=True)

    views = [("Simulated detector (sim.py)", "typed", "placeholder"), ("Simulated detector (sim.py)", "numbered", "placeholder_numbered"),
             ("Simulated detector (sim.py)", "pseudonym", "pseudo_trace")]
    for cfg in ("A", "B"):
        for prop in ("prop", "noprop"):
            for style, lab in (("typed", "typed"), ("numbered", "numbered"), ("pseudo", "pseudonym")):
                if prop == "noprop" and style == "pseudo":
                    continue
                views.append((CFG_NAME[cfg] + ("" if prop == "prop" else ", no propagation"), lab, f"pres|{cfg}|{prop}|{style}"))
    rows = []
    prev = {}
    if (RES / "presidio_views.csv").exists() and reuse:        # --reuse: keep probe rows already computed with the same number of splits
        import csv
        prev = {r["view_key"]: {k: (float(v) if k not in ("detector", "view", "view_key") else v) for k, v in r.items()}
                for r in csv.DictReader(open(RES / "presidio_views.csv")) if int(r["n_splits"]) == n_splits}
    hdr = (f"{'detector':46s} {'view':10s} {'localized':>14s} {'false al.':>9s} {'struct':>7s} {'content':>7s} {'identity':>8s} "
           f"{'w_entity':>8s} {'w_recip':>8s} | {'PII read.':>9s} {'name':>6s} {'email':>6s} {'phone':>6s} {'addr':>6s} {'street':>6s} {'cid':>6s} "
           f"{'traces exp.':>11s} {'link rec.':>9s} {'link prec.':>10s}")
    lines += ["", f"Token views rendered from each detector. Probe: sim.py's evaluate(), trained and tested on the same view, {n_splits} user-level "
              f"splits (seeds {SIM['SEED']}..{SIM['SEED'] + n_splits - 1}), mean (sd) in %. 'street' = address mentions whose 'number street' "
              f"part is still readable (sim.py's address metric needs the complete 'number street, city' string).", hdr]
    print("\n".join(lines[-2:]), flush=True)
    for det_name, lab, v in views:
        t0 = time.time()
        if v in prev:
            row = prev[v]
        else:
            r = SIM["evaluate"](corpus, v, n_splits=n_splits)
            m, sd = r.drop(columns="split").mean(), r.drop(columns="split").std()
            lk = SIM["leakage"](corpus, v); ln = SIM["linkability"](corpus, v)
            street = address_street_readable(v)
            row = dict(detector=det_name, view=lab, view_key=v, n_splits=n_splits,
                       localized=round(100 * m["localized"], 2), localized_sd=round(100 * sd["localized"], 2),
                       flagged=round(100 * m["flagged"], 2), false_alarm=round(100 * m["false_alarm"], 2), false_alarm_sd=round(100 * sd["false_alarm"], 2),
                       loc_structural=round(100 * m["loc_structural"], 2), loc_content=round(100 * m["loc_content"], 2),
                       loc_identity=round(100 * m["loc_identity"], 2), loc_wrong_entity=round(100 * m["loc:wrong_entity"], 2),
                       loc_wrong_recipient=round(100 * m["loc:wrong_recipient"], 2),
                       pii_strings_readable=round(100 * lk["leak_all"], 2),
                       **{f"readable_{k}": round(100 * lk.get(f"leak_{k}", float("nan")), 2) for k in ("name", "email", "phone", "address", "cid",
                                                                                                        "phone_last4", "email_spelled_out")},
                       readable_address_street=round(100 * street, 2),
                       traces_with_readable_identifier=round(100 * lk["traces_exposed"], 2),
                       same_user_pairs_linkable=round(100 * ln["link_recall"], 2), link_precision=round(100 * ln["link_precision"], 2),
                       predicted_pairs=ln["predicted_pairs"], true_pairs=ln["true_pairs"])
        rows.append(row)
        line = (f"{det_name:46s} {lab:10s} {row['localized']:6.1f} ({row['localized_sd']:4.1f}) {row['false_alarm']:9.1f} {row['loc_structural']:7.1f} "
                f"{row['loc_content']:7.1f} {row['loc_identity']:8.1f} {row['loc_wrong_entity']:8.1f} {row['loc_wrong_recipient']:8.1f} | "
                f"{row['pii_strings_readable']:9.1f} {row['readable_name']:6.1f} {row['readable_email']:6.1f} {row['readable_phone']:6.1f} "
                f"{row['readable_address']:6.1f} {row['readable_address_street']:6.1f} {row['readable_cid']:6.1f} "
                f"{row['traces_with_readable_identifier']:11.1f} {row['same_user_pairs_linkable']:9.1f} {row['link_precision']:10.1f}")
        lines.append(line)
        print(line, f"  [{time.time() - t0:.0f}s]", flush=True)
        write_csv(RES / "presidio_views.csv", rows)
    by = {(r["detector"], r["view"]): r for r in rows}
    lines += ["", "Typed versus numbered, same detector (numbered minus typed, points):"]
    for det_name in dict.fromkeys(r["detector"] for r in rows):
        a, b = by[(det_name, "typed")], by[(det_name, "numbered")]
        lines.append(f"  {det_name:46s} localized {b['localized'] - a['localized']:+6.1f}   identity faults {b['loc_identity'] - a['loc_identity']:+6.1f}"
                     f"   wrong_entity {b['loc_wrong_entity'] - a['loc_wrong_entity']:+6.1f}   wrong_recipient "
                     f"{b['loc_wrong_recipient'] - a['loc_wrong_recipient']:+6.1f}   false alarms {b['false_alarm'] - a['false_alarm']:+5.1f}")
    txt = "\n".join(lines)
    (HERE / "presidio_report.txt").write_text(txt + "\n")
    print("\nwrote presidio_report.txt and results/presidio_*.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dp = sub.add_parser("detect"); dp.add_argument("--workers", type=int, default=6)
    sp = sub.add_parser("score"); sp.add_argument("--splits", type=int, default=5); sp.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    if a.cmd == "detect":
        detect(a.workers)
    else:
        score(a.splits, a.reuse)
