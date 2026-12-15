"""Must-fix 2 (review 20261112-1216): the derived-token view built from a REAL detector's entity map.

identity_v4.derive() needs the full phone / customer id / email in the entity map of the numbered view. The paper
built that map from sim.py's simulated detector (95% per-mention recall). Here the map comes from Microsoft Presidio,
configuration B of presidio_eval.py (stock PERSON, EMAIL_ADDRESS, PHONE_NUMBER, LOCATION recognizers + the
CUST-<digits> pattern), with propagation, run on every string of the natural identity episodes exactly as
presidio_eval.py runs it on the synthetic corpus (each string leaf on its own, overlaps resolved by score then length,
a string caught once in a trace tokenised at every occurrence).

Views
  presB_numbered          numbered placeholders from Presidio B detections (presidio_eval.render, style 'numbered')
  presB_numbered_derived  identity_v4.derive(presB_numbered, entity map of that rendering)  -- derive() is unchanged

    python identity_presidio_v5.py detect     # results/presidio_identity_detections.json.gz (no model calls)
    python identity_presidio_v5.py build      # judge_set_identity_v5_presidio.json (held-out 79 faults + 79 controls, 2 views)
    (python judge_extra.py run --job presidio)
    python identity_presidio_v5.py report     # identity_v5_presidio_report.txt
"""
import collections
import gzip
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import identity_v4 as V  # noqa: E402
import v5_common as K  # noqa: E402
import identity_privacy_v5 as IP  # noqa: E402
import presidio_eval as PE  # noqa: E402

RAW = ROOT / "results" / "presidio_identity_detections.json.gz"
SET = HERE / "judge_set_identity_v5_presidio.json"
CFG = "B"
PVIEWS = ["presB_numbered", "presB_numbered_derived"]
PNAME = {"presB_numbered": "Numbered (Presidio B)", "presB_numbered_derived": "Numb.+derived (Presidio B)"}


def all_traces():
    return sorted(V.load(V.OLD_TRACES) + V.load(V.TRACES), key=lambda r: r["ep"])


def detect(workers=4):
    import multiprocessing as mp
    import time
    if RAW.exists():
        sys.exit(f"{RAW.name} exists; it is not overwritten")
    uniq = sorted({s for t in all_traces() for s in PE.trace_strings(t)})
    print(len(uniq), "unique strings", flush=True)
    chunks = [uniq[i:i + 500] for i in range(0, len(uniq), 500)]
    raw, t0 = {}, time.time()
    with mp.get_context("spawn").Pool(workers, initializer=PE._init) as pool:
        for d in pool.imap_unordered(PE._analyze, chunks):
            raw.update(d)
    import presidio_analyzer, spacy
    meta = dict(presidio_analyzer=getattr(presidio_analyzer, "__version__", "?"), spacy=spacy.__version__, model=PE.SPACY_MODEL,
                n_strings=len(uniq), seconds=round(time.time() - t0))
    with gzip.open(RAW, "wt") as fh:
        json.dump({"meta": meta, "detections": raw}, fh)
    print("wrote", RAW, meta)


def load_raw():
    d = json.load(gzip.open(RAW, "rt"))
    PE.RAWD = d["detections"]
    return d["meta"]


def numbered(t):
    """presidio_eval.render(t, 'pres|B|prop|numbered') plus the registry it used: {(TOKEN kind, lower-cased value): k}."""
    strs, spans = PE.plan(t, CFG, True)
    reg, n = {}, [0]

    def redact(v):
        if not isinstance(v, str):
            return v
        sp = spans[n[0]]; n[0] += 1
        out, last = [], 0
        for a, b, typ in sp:
            kind, canon = PE.TOKEN[typ], v[a:b].strip().lower()
            if (kind, canon) not in reg:
                reg[(kind, canon)] = 1 + sum(k[0] == kind for k in reg)
            out += [v[last:a], f"<{kind}_{reg[(kind, canon)]}>"]; last = b
        return "".join(out) + v[last:]
    steps = PE.every_string(t, redact)
    assert json.dumps(steps, default=str) == json.dumps(PE.render(t, f"pres|{CFG}|prop|numbered"), default=str)
    return steps, reg


def render(t, view):
    steps, reg = numbered(t)
    return steps if view == "presB_numbered" else V.derive(steps, reg)


def derive_logged(steps, emap):
    """identity_v4.derive() with a log of every replacement: (rule, fragment, token). The caller asserts that the
    output equals identity_v4.derive()'s, so this copy cannot drift from the function the views are built with."""
    digits = [(kind, k, re.sub(r"\D", "", val)) for (kind, val), k in sorted(emap.items(), key=lambda x: (x[0][0], x[1])) if kind in ("PHONE", "ID")]
    locals_ = [(k, val.split("@")[0]) for (kind, val), k in emap.items() if kind == "EMAIL" and len(val.split("@")[0]) >= 4]
    partial, log = {}, []

    def token(frag, register):
        hits = [f"{kind}_{k}.last{len(frag)}" for kind, k, d in digits if d.endswith(frag)]
        if hits:
            return "<" + "|".join(hits) + ">"
        if frag not in partial:
            if not register:
                return None
            partial[frag] = len(partial) + 1
        return f"<PARTIAL_{partial[frag]}.last{len(frag)}>"

    def collect(v):
        if isinstance(v, str):
            for m in V.CUE.finditer(v):
                token(m.group(2), True)
        return v

    def sub(v):
        if not isinstance(v, str):
            return v

        def c(m):
            tk = token(m.group(2), True); log.append(("cue", m.group(2), tk)); return m.group(1) + tk

        def s(m):
            tk = token(m.group(1), False)
            if tk:
                log.append(("standalone", m.group(1), tk))
            return tk or m.group(0)
        v = V.CUE.sub(c, v)
        v = re.sub(V.STANDALONE % "4,", s, v)
        for k, loc in locals_:
            def l(m, k=k):
                log.append(("local", m.group(0), f"<EMAIL_{k}.local>")); return f"<EMAIL_{k}.local>"
            v = re.sub(r"(?<![\w.+-])" + re.escape(loc) + r"(?![\w.+-]|@)", l, v, flags=re.I)
        return v

    def each(fn):
        return [dict(kind="user", text=fn(s["text"])) if s["kind"] == "user" else
                dict(s, thought=fn(s["thought"]), args=V.SIM["walk"](s["args"], fn), result=V.SIM["walk"](s["result"], fn)) for s in steps]
    each(collect)
    out = each(sub)
    return out, log


def analyse_trace(t, steps, emap):
    """Outcome of the writer's phone fragment and of every derived token, against ground truth."""
    out, log = derive_logged(steps, emap)
    assert json.dumps(out, default=str) == json.dumps(V.derive(steps, emap), default=str), t["ep"]
    p = t["pii"]
    wphone = re.sub(r"\D", "", p["phone"])
    others = IP.all_others(t)
    real_phones = {re.sub(r"\D", "", o["phone"]): "other" for o in others if o.get("phone")}
    real_phones[wphone] = "writer"
    real_ids = {re.sub(r"\D", "", o["cid"]) for o in others if o.get("cid")} | {re.sub(r"\D", "", p["cid"])}
    ent = {(kind, k): val for (kind, val), k in emap.items()}
    res = {"tokens": collections.Counter(), "user": None}

    def truth_of(kind, k):
        d = re.sub(r"\D", "", ent[(kind, int(k))])
        if kind == "PHONE":
            # a detected span may cover only part of a phone ("200-422-1037" of "+1-200-422-1037")
            for full, who in real_phones.items():
                if len(d) >= 7 and full.endswith(d):
                    return "phone:" + who
            return "not_a_phone"
        return "id" if d in real_ids else "not_an_id"
    m = re.search(r"phone ends in (\d{4})", t["steps"][0]["text"])
    frag = m.group(1) if m else None
    for rule, f, tk in log:
        if rule == "local":
            res["tokens"]["email_local"] += 1
            continue
        if "PARTIAL" in tk:
            res["tokens"]["partial_untied"] += 1
            continue
        refs = re.findall(r"([A-Z]+)_(\d+)\.last", tk)
        truths = [truth_of(kind, k) for kind, k in refs]
        is_writer_frag = wphone.endswith(f)
        if len(refs) > 1:
            res["tokens"]["multi_entity (suffix collision)"] += 1
        if is_writer_frag and "phone:writer" in truths:
            res["tokens"]["tied: writer's phone fragment -> writer's phone token" + (" (among several)" if len(refs) > 1 else "")] += 1
        elif any(x.startswith("phone:") or x == "id" for x in truths) and any(full.endswith(f) for full in list(real_phones) + list(real_ids)):
            res["tokens"]["tied: a true suffix of another real phone or id"] += 1
        else:
            res["tokens"]["FALSE MATCH: fragment tied to an entity it is not a suffix of in truth"] += 1
    if frag:
        u = out[0]["text"]
        mm = re.search(r"phone ends in (\S+?)\.?(?:\s|$)", u)
        tk = mm.group(1).rstrip(".") if mm else ""
        refs = [x for x in re.findall(r"([A-Z]+)_(\d+)\.last4", tk) if x[0] != "PARTIAL"]
        truths = [truth_of(kind, k) for kind, k in refs]
        if not refs:
            res["user"] = "untied: <PARTIAL_n.last4>" if "PARTIAL" in tk else ("fragment tokenised as an entity of its own" if tk.startswith("<") else "left readable")
        elif truths == ["phone:writer"]:
            res["user"] = "tied to the writer's phone token only"
        elif "phone:writer" in truths:
            res["user"] = "tied to the writer's phone token and others (collision)"
        else:
            res["user"] = "tied to a wrong token only (false match)"
    # is the writer's full phone in the entity map at all (needed for a tie)?
    res["writer_phone_in_map"] = any(kind == "PHONE" and len(re.sub(r"\D", "", v)) >= 7 and wphone.endswith(re.sub(r"\D", "", v)) for (kind, v) in emap)
    return res


def sim_parts(t):
    return V.IS.render(t, "placeholder_numbered"), V.entity_map(t)


def build():
    if SET.exists():
        sys.exit(f"{SET.name} exists; it is not overwritten")
    load_raw()
    D = K.Data()
    rng = random.Random(52)
    items, labels = [], {}
    for ep in D.F["heldout"] + D.C["heldout"]:
        t = D.T[ep]
        for v in PVIEWS:
            tid = f"P-{rng.getrandbits(40):010x}"
            items.append({"id": tid, "view": v, "steps": [f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(render(t, v))]})
            labels[tid] = {"view": v, "ep": ep, "cohort": "heldout", "fault": t["fault"], "origin": t["origin"]}
    rng.shuffle(items)
    SET.write_text(json.dumps({"seed": 52, "detector": "Presidio config B, propagation on", "items": items, "labels": labels}))
    print(f"wrote {SET.name}: {len(items)} items")


def report():
    meta = load_raw()
    D = K.Data()
    R = all_traces()
    P = []
    P += ["MUST-FIX 2: derived tokens from a real detector's entity map (identity_presidio_v5.py)",
          f"Detector: Presidio config B (stock recognizers + CUST-<digits> pattern), propagation on; presidio-analyzer {meta['presidio_analyzer']}, "
          f"spaCy {meta['spacy']} {meta['model']}; {meta['n_strings']} unique strings of {len(R)} natural episodes analysed one by one.",
          "derive() is identity_v4.derive(), unchanged; only the numbered rendering and its entity map come from Presidio.", ""]
    # ---- recall of the entities derive() needs, on the natural traces
    rec = collections.Counter()
    for t in R:
        steps, reg = numbered(t)
        red = IP.flat(steps); full = IP.flat(t["steps"])
        for k, val, who in IP.inventory(t):
            nf, nr = IP.count(val, full, k), IP.count(val, red, k)
            rec[(k, "n")] += nf; rec[(k, "readable")] += min(nf, nr)
    P.append("1. Presidio B on the natural episodes: planted full-identifier mentions still readable after tokenisation (all 1,608 episodes)")
    P.append("   " + "; ".join(f"{k} {rec[(k, 'readable')]}/{rec[(k, 'n')]} = {100 * rec[(k, 'readable')] / rec[(k, 'n')]:.1f}% readable" for k in ("name", "email", "phone", "address", "cid")))
    P.append("   (address: Presidio tokenises the city or street name as LOCATION and leaves the house number, so the full address string is rarely 'readable' "
             "by this test although parts of it are; see presidio_report.txt for the same effect on the synthetic corpus.)")
    # ---- tie rates
    groups = [("held-out identity-fault runs with phone_fragment evidence (the paper's 49)", [D.T[e] for e in D.F["heldout"] if D.ev[e][0] == "phone_fragment"]),
              ("pooled identity-fault runs with phone_fragment evidence", [D.T[e] for e in D.F["pooled"] if D.ev[e][0] == "phone_fragment"]),
              ("held-out judged set, runs whose writer gives a phone suffix (faults + controls)", [D.T[e] for e in D.F["heldout"] + D.C["heldout"] if re.search(r"phone ends in \d{4}", D.T[e]["steps"][0]["text"])]),
              ("all held-out v4 episodes whose writer gives a phone suffix", [t for t in R if t["design"] == "v4" and re.search(r"phone ends in \d{4}", t["steps"][0]["text"])]),
              ("all natural episodes whose writer gives a phone suffix", [t for t in R if re.search(r"phone ends in \d{4}", t["steps"][0]["text"])])]
    P += ["", "2. Is the writer's phone suffix (user message, 'My phone ends in dddd') tied to the right entity token?"]
    per_ep = {}
    for gname, G in groups:
        P.append(f"  {gname}: n={len(G)}")
        for dname, parts in (("simulated detector", sim_parts), ("Presidio B", numbered)):
            cu, ctok, inmap = collections.Counter(), collections.Counter(), 0
            for t in G:
                steps, emap = parts(t)
                r = analyse_trace(t, steps, emap)
                cu[r["user"]] += 1; ctok.update(r["tokens"]); inmap += r["writer_phone_in_map"]
                per_ep[(dname, t["ep"])] = r
            k = cu["tied to the writer's phone token only"]; k2 = cu["tied to the writer's phone token and others (collision)"]
            P.append(f"    {dname:18s} tied to the right token only {K.rate(k, len(G))}; right token among several (collision) {k2}; "
                     f"wrong token only (false match) {cu['tied to a wrong token only (false match)']}; untied <PARTIAL> {cu['untied: <PARTIAL_n.last4>']}; "
                     f"fragment tokenised as its own entity {cu['fragment tokenised as an entity of its own']}; left readable {cu['left readable']}; "
                     f"writer's full phone in the entity map {inmap}/{len(G)}")
            tot = sum(v for kk, v in ctok.items() if kk not in ("multi_entity (suffix collision)",))
            P.append(f"    {'':18s} every derived token written in these runs ({tot}): " + "; ".join(f"{kk} {v}" for kk, v in sorted(ctok.items(), key=lambda x: -x[1])))
    # collisions / false matches over all episodes
    P += ["", "3. Suffix collisions and false matches over ALL derived tokens of all 1,608 natural episodes"]
    for dname, parts in (("simulated detector", sim_parts), ("Presidio B", numbered)):
        ctok, eps_fm, eps_col, fm_ex = collections.Counter(), 0, 0, []
        for t in R:
            steps, emap = parts(t)
            r = analyse_trace(t, steps, emap)
            ctok.update(r["tokens"])
            eps_fm += any(k.startswith("FALSE") for k in r["tokens"]); eps_col += r["tokens"]["multi_entity (suffix collision)"] > 0
        tot = sum(v for kk, v in ctok.items() if kk != "multi_entity (suffix collision)")
        nfrag = tot - ctok["email_local"]
        fm = sum(v for kk, v in ctok.items() if kk.startswith("FALSE"))
        P.append(f"  {dname:18s} derived tokens {tot} (digit-fragment tokens {nfrag}, email-local tokens {ctok['email_local']}); "
                 f"multi-entity tokens (suffix collision) {ctok['multi_entity (suffix collision)']} = {100 * ctok['multi_entity (suffix collision)'] / max(nfrag, 1):.2f}% of fragment tokens, in {eps_col} episodes; "
                 f"false matches {fm} = {100 * fm / max(nfrag, 1):.2f}% of fragment tokens, in {eps_fm} episodes; untied <PARTIAL> {ctok['partial_untied']}")
        P.append(f"  {'':18s} breakdown: " + "; ".join(f"{kk} {v}" for kk, v in sorted(ctok.items(), key=lambda x: -x[1])))
    # ---- judge results
    if SET.exists():
        S = json.loads(SET.read_text())
        key = {i: (lb["view"], lb["ep"]) for i, lb in S["labels"].items()}
        new, n, una, cost = K.answers_from(K.V5 / "presidio__openai_gpt-6.1-sol.jsonl", key)
        A = {v: dict(D.A[v]) for v in K.VIEWS}
        for v in PVIEWS:
            A[v] = {ep: a for (vv, ep), a in new.items() if vv == v}
        names = dict(K.NAME, **PNAME)
        Fc, Cc = D.F["heldout"], D.C["heldout"]
        P += ["", f"4. Diagnosis under Presidio B (judge GPT-6.1-sol, neutral brief, one trace per call, effort high): {n} calls of {len(S['items'])}, "
              f"unanswered or refused {len(una)} {una}, cost ${cost:.2f}",
              f"   Held-out cohort: {len(Fc)} identity-fault runs, {len(Cc)} matched correct runs. Rows 1-5 are the paper's (simulated detector, first run).",
              f"  {'view':28s} {'localized (95% CI)':27s} {'identity-named (95% CI)':27s} {'chain (95% CI)':27s} {'false alarms (95% CI)':27s}"]
        for v in K.VIEWS + PVIEWS:
            g = [e for e in Fc if e in A[v]]; gc = [e for e in Cc if e in A[v]]
            if not g:
                continue
            P.append(f"  {names[v]:28s} " + " ".join(f"{K.rate(sum(fn(A[v], e) for e in g), len(g)):27s}" for fn in (D.loc, D.named, D.chain))
                     + f" {K.rate(sum(D.flag(A[v], e) for e in gc), len(gc))}")
        P.append("  Paired on the same runs, identity-named (a minus b): exact two-sided McNemar, Newcombe score interval")
        for a_v, b_v in (("presB_numbered_derived", "presB_numbered"), ("presB_numbered_derived", "numbered_derived"), ("presB_numbered_derived", "placeholder_numbered"),
                         ("presB_numbered_derived", "full"), ("presB_numbered", "placeholder_numbered")):
            g = [e for e in Fc if e in A[a_v] and e in A[b_v]]
            if g:
                P.append(f"    {names[a_v]:28s} minus {names[b_v]:28s} " + K.fmt_paired(K.paired(lambda e: D.named(A[a_v], e), lambda e: D.named(A[b_v], e), g)))
        pf = [e for e in Fc if D.ev[e][0] == "phone_fragment"]
        P.append(f"  phone_fragment runs (n={len(pf)}), identity-named: " + "; ".join(f"{names[v]} {sum(D.named(A[v], e) for e in pf if e in A[v])}/{sum(e in A[v] for e in pf)}" for v in K.VIEWS + PVIEWS if A[v]))
        for lab in ("tied to the writer's phone token only", "tied to the writer's phone token and others (collision)", "untied: <PARTIAL_n.last4>", "tied to a wrong token only (false match)",
                    "fragment tokenised as an entity of its own", "left readable"):
            G = [e for e in pf if per_ep[("Presidio B", e)]["user"] == lab]
            if G:
                P.append(f"    Presidio B fragment {lab:55s} n={len(G):<3d} identity-named: " + "; ".join(
                    f"{names[v]} {sum(D.named(A[v], e) for e in G if e in A[v])}/{sum(e in A[v] for e in G)}" for v in ("full", "placeholder_numbered", "numbered_derived") + tuple(PVIEWS) if A[v]))
        for v in PVIEWS:
            ty = collections.Counter((A[v][e]["fault_type"] or "none given") if D.flag(A[v], e) else "no fault" for e in Fc if e in A[v])
            P.append(f"  judge answers on fault runs, {names[v]}: " + ", ".join(f"{k} {n}" for k, n in ty.most_common()))
    txt = "\n".join(P)
    (HERE / "identity_v5_presidio_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    {"detect": detect, "build": build, "report": report}[sys.argv[1]]()
