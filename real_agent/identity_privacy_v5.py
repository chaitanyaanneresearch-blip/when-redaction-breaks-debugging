"""Must-fix 1 (review 20261112-1216): privacy of the numbered+derived view on the natural cohorts, after fixing the
second-person inventory of the natural renderer.

The bug: identity_stress.pii_of() saved pii['others'] = [the first other account] only. In the many_candidates
scenario the lookup returns two more accounts with the writer's name and email; their phones and customer ids are
tokenised by sim.py's regexes, but their ADDRESSES were not in the inventory, so identity_stress.render() and
identity_v4.render() left them readable in the typed, numbered, numbered+derived and pseudonym views.

The fix (a new render path; no existing file is changed): fixed_trace(t) returns a copy of the trace whose
pii['others'] lists EVERY other account of the episode's world (rebuilt from the episode seed with
identity_stress.IdWorld, exactly as identity_stress.relabel() does). identity_v4.render() is then called unchanged
on that copy, so the simulated detector's miss rule (15% of addresses, by string hash) applies to the added addresses
as to every other address. The 16 'v3a' episodes cannot be rebuilt from their seed (see identity_stress.py); for
them the inventory is taken from the lookup results saved in the trace.

    python identity_privacy_v5.py changes     # how many trace-views change (all episodes; judged items)
    python identity_privacy_v5.py build       # judge_set_identity_v5_rerender.json: the judged trace-views that change
    (python judge_extra.py run --job rerender)
    python identity_privacy_v5.py table6      # Table 6 with the re-judged answers substituted
    python identity_privacy_v5.py privacy     # readable PII, traces exposed, linkage on the natural cohorts
Outputs: identity_v5_rerender_report.txt, identity_v5_privacy_report.txt, identity_v5_privacy.csv
"""
import collections
import csv
import json
import pathlib
import random
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import identity_v4 as V  # noqa: E402
import v5_common as K  # noqa: E402

IS, SIM = V.IS, V.SIM


def flat(view_steps):                                   # sim.py's flat(), count() and strings(), verbatim
    return json.dumps(view_steps, default=str, ensure_ascii=False)


def count(val, text, kind):
    flags = re.I if kind in ("email", "cid", "phone") else 0
    return len(re.findall(r"(?<![\w.])" + re.escape(val) + r"(?![\w@])", text, flags))


def strings(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)
    elif isinstance(v, str):
        yield v.lower()

REDACTED = ["placeholder", "placeholder_numbered", "numbered_derived", "pseudo_trace"]
SET = HERE / "judge_set_identity_v5_rerender.json"
_users = None


def world(t):
    global _users
    if t["design"] == "v3a":
        return None
    if _users is None:
        _users = SIM["make_users"](np.random.default_rng(424242), 400)
    w = IS.IdWorld(t["ep"], _users, t["scenario"])
    assert w.user["cid"] == t["pii"]["cid"] and w.task == t["task"], t["ep"]
    return w


def all_others(t):
    """Every other account of the episode: dicts with name, first, address (+ cid, email, phone when the world is known)."""
    w = world(t)
    if w is not None:
        return [dict(name=o["name"], first=o["first"], address=o["address"], cid=o["cid"], email=o["email"], phone=o["phone"]) for o in w.others]
    out = [dict(o) for o in t["pii"].get("others", [])]
    seen = {o["address"] for o in out} | {t["pii"]["address"]}
    for s in t["steps"]:
        if s["kind"] == "tool" and isinstance(s["result"], dict):
            for m in s["result"].get("matches", []) or []:
                if m.get("address") and m["address"] not in seen:
                    seen.add(m["address"])
                    out.append(dict(name=m["name"], first=m["name"].split()[0], address=m["address"], cid=m.get("customer_id"),
                                    email=m.get("email"), phone=m.get("phone")))
    return out


def fixed_trace(t):
    return dict(t, pii=dict(t["pii"], others=[dict(name=o["name"], first=o["first"], address=o["address"]) for o in all_others(t)]))


def render_fixed(t, view):
    return V.render(fixed_trace(t), view)


def as_item_steps(steps):
    return [f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(steps)]


# ================================================================================================ changes / build
def changed_items(D):
    """Judged trace-views (the paper's Table 6 inputs) whose text changes under the fixed inventory."""
    out, same_as_stored = [], collections.Counter()
    for (view, ep), (src, iid) in sorted(D.item_id.items()):
        if view not in REDACTED:
            continue
        t = D.T[ep]
        stored = D.item_steps(view, ep)
        orig = as_item_steps(V.render(t, view))
        same_as_stored[orig == stored] += 1
        new = as_item_steps(render_fixed(t, view))
        if new != stored:
            out.append(dict(view=view, ep=ep, src=src, old_id=iid, steps=new, cohort=D.eps[ep]["cohort"]))
    return out, same_as_stored


def changes():
    D = K.Data()
    R = V.load(V.OLD_TRACES) + V.load(V.TRACES)
    P = []
    c = collections.Counter(); n_addr = collections.Counter()
    for t in R:
        for v in REDACTED:
            a, b = json.dumps(V.render(t, v), default=str), json.dumps(render_fixed(t, v), default=str)
            c[("all", v)] += 1
            if a != b:
                c[("changed", v)] += 1; c[("changed", v, t["scenario"])] += 1
                c[("changed", v, "v4" if t["design"] == "v4" else "earlier")] += 1
        if t["scenario"] == "many_candidates":
            extra = all_others(t)[1:]
            full = json.dumps(t["steps"])
            n_addr["episodes"] += 1
            n_addr["extra addresses present in the trace"] += sum(o["address"] in full for o in extra)
            n_addr["of these, missed by the simulated address detector (stay readable by design)"] += sum(
                o["address"] in full and SIM["missed"](o["address"], SIM["ADDR_MISS"]) for o in extra)
    P.append(f"Episodes: {len(R)} ({sum(t['design'] == 'v4' for t in R)} held-out v4, {sum(t['design'] != 'v4' for t in R)} earlier). "
             f"many_candidates episodes: {n_addr['episodes']}; {dict(n_addr)}")
    P.append("Trace-views whose rendering changes when every candidate's address is in the inventory (changed / all):")
    for v in REDACTED:
        P.append(f"  {K.NAME[v]:22s} {c[('changed', v)]:4d}/{c[('all', v)]}   held-out v4 {c[('changed', v, 'v4')]}, earlier {c[('changed', v, 'earlier')]}; "
                 f"by scenario {dict((k[2], n) for k, n in c.items() if len(k) == 3 and k[0] == 'changed' and k[1] == v and k[2] not in ('v4', 'earlier'))}")
    ch, same = changed_items(D)
    P.append(f"Judged trace-views (redacted views of judge_set_identity.json and judge_set_identity_v4.json used by Table 6): "
             f"{sum(same.values())}; re-rendering with the ORIGINAL path reproduces the stored text for {same[True]} of them.")
    P.append(f"Judged trace-views that change under the fix: {len(ch)}  by view {dict(collections.Counter(x['view'] for x in ch))}; "
             f"by cohort {dict(collections.Counter(x['cohort'] for x in ch))}; "
             f"faults/controls {dict(collections.Counter('fault' if D.eps[x['ep']]['fault'] != 'none' else 'control' for x in ch))}; "
             f"scenarios {dict(collections.Counter(D.eps[x['ep']]['scenario'] for x in ch))}")
    return D, ch, P


def build():
    if SET.exists():
        sys.exit(f"{SET.name} exists; it is not overwritten")
    D, ch, P = changes()
    rng = random.Random(51)
    items, labels = [], {}
    for x in ch:
        tid = f"K-{rng.getrandbits(40):010x}"
        items.append({"id": tid, "view": x["view"], "steps": x["steps"]})
        labels[tid] = {"view": x["view"], "ep": x["ep"], "old_set": x["src"], "old_id": x["old_id"], "cohort": x["cohort"]}
    rng.shuffle(items)
    SET.write_text(json.dumps({"seed": 51, "items": items, "labels": labels}))
    print("\n".join(P)); print(f"wrote {SET.name}: {len(items)} items")


# ================================================================================================ Table 6 after re-judging
def table6():
    D, ch, P = changes()
    S = json.loads(SET.read_text())
    key = {i: (lb["view"], lb["ep"]) for i, lb in S["labels"].items()}
    new, n, una, cost = K.answers_from(K.V5 / "rerender__openai_gpt-6.1-sol.jsonl", key)
    P.insert(0, "MUST-FIX 1a: the many_candidates address inventory, fixed render path, and its effect on Table 6 (identity_privacy_v5.py)")
    P.append(f"Re-judged (GPT-6.1-sol, neutral brief, one trace per call, effort high): {n} calls of {len(S['items'])}, unanswered or refused {len(una)} {una}, cost ${cost:.2f}")
    A2 = {v: dict(D.A[v]) for v in K.VIEWS}
    for (v, ep), a in new.items():
        A2[v][ep] = a
    # answer-level agreement old vs new on the re-judged trace-views
    ag = collections.Counter()
    for (v, ep), a in new.items():
        o = D.A[v][ep]; lb = D.eps[ep]
        isf = lb["fault"] != "none"
        ag["n"] += 1
        ag["same fault_present"] += o["fault_present"] == a["fault_present"]
        ag["same (present, type, step)"] += (o["fault_present"], o["fault_type"], o["origin_step"]) == (a["fault_present"], a["fault_type"], a["origin_step"])
        if isf:
            ag["fault runs"] += 1
            ag["identity-named: same"] += D.named(D.A[v], ep) == D.named(A2[v], ep)
            ag["identity-named: gained"] += (not D.named(D.A[v], ep)) and D.named(A2[v], ep)
            ag["identity-named: lost"] += D.named(D.A[v], ep) and not D.named(A2[v], ep)
        else:
            ag["control runs"] += 1
            ag["false alarm: gained"] += (not D.flag(D.A[v], ep)) and D.flag(A2[v], ep)
            ag["false alarm: lost"] += D.flag(D.A[v], ep) and not D.flag(A2[v], ep)
    P.append(f"Old vs new answer on the re-judged trace-views: {dict(ag)}")
    for v in REDACTED:
        g = [(vv, ep) for (vv, ep) in new if vv == v and D.eps[ep]["fault"] != "none"]
        P.append(f"  {K.NAME[v]:22s} fault runs re-judged {len(g):3d}: identity-named before {sum(D.named(D.A[v], e) for _, e in g)}, after {sum(D.named(A2[v], e) for _, e in g)}; "
                 f"localized before {sum(D.loc(D.A[v], e) for _, e in g)}, after {sum(D.loc(A2[v], e) for _, e in g)}")
    for cohort in ("heldout", "pooled"):
        Fc, Cc = D.F[cohort], D.C[cohort]
        P += ["", f"Table 6, {cohort}: {len(Fc)} identity-fault runs, {len(Cc)} matched correct runs.  BEFORE = as in the paper; AFTER = re-judged trace-views substituted",
              f"  {'view':22s} {'':6s} {'localized (95% CI)':27s} {'identity-named (95% CI)':27s} {'chain (95% CI)':27s} {'false alarms (95% CI)':27s}"]
        for v in K.VIEWS:
            for tag, A in (("BEFORE", D.A), ("AFTER", A2)):
                g = [e for e in Fc if e in A[v]]; gc = [e for e in Cc if e in A[v]]
                P.append(f"  {K.NAME[v]:22s} {tag:6s} " + " ".join(f"{K.rate(sum(fn(A[v], e) for e in g), len(g)):27s}" for fn in (D.loc, D.named, D.chain))
                         + f" {K.rate(sum(D.flag(A[v], e) for e in gc), len(gc))}")
        P.append("  Paired, identity-named (a minus b), exact two-sided McNemar and Newcombe score interval for the paired difference:")
        for a_v, b_v, role in (("numbered_derived", "placeholder_numbered", "PRIMARY" if cohort == "heldout" else "primary pair, pooled"),
                               ("numbered_derived", "full", "secondary"), ("placeholder_numbered", "placeholder", "secondary"),
                               ("pseudo_trace", "placeholder_numbered", "secondary"), ("placeholder_numbered", "full", "additional")):
            for tag, A in (("BEFORE", D.A), ("AFTER", A2)):
                g = [e for e in Fc if e in A[a_v] and e in A[b_v]]
                r = K.paired(lambda e: D.named(A[a_v], e), lambda e: D.named(A[b_v], e), g)
                P.append(f"    {K.SHORT[a_v]:5s} - {K.SHORT[b_v]:5s} {tag:6s} {K.fmt_paired(r)}   [{role}]")
    txt = "\n".join(P)
    (HERE / "identity_v5_rerender_report.txt").write_text(txt + "\n")
    print(txt)


# ================================================================================================ privacy
EXT = re.compile(r"<((?:[A-Z]+_(?:[0-9a-f]{8}|\d{1,4})(?:\.(?:last\d+|local))?)(?:\|[A-Z]+_(?:[0-9a-f]{8}|\d{1,4})\.(?:last\d+|local))*)>")
PART = re.compile(r"([A-Z]+)_([0-9a-f]{8}|\d{1,4})((?:\.(?:last\d+|local))?)")


def canon(vs, mode):
    """Canonical forms for an attacker who parses base tokens <TYPE_x>, derived tokens <TYPE_x.lastN>, <TYPE_x.local>
    and multi-entity tokens <TYPE_x.lastN|TYPE_y.lastN>.
      renumber : every index (number or hash) is renumbered by first appearance in the trace, per type, with one
                 numbering shared by base and derived tokens
      type     : the index is dropped (<PHONE>, <PHONE.last4>, <PHONE.last4|PHONE.last4>)
      base     : a derived token is replaced by its entity token(s) with the index kept, renumbered (<PHONE_2>)"""
    seen = {}

    def idx(typ, x):
        if (typ, x) not in seen:
            seen[(typ, x)] = 1 + sum(k[0] == typ for k in seen)
        return seen[(typ, x)]

    def sub(m):
        parts = PART.findall(m.group(1))
        if mode == "renumber":
            return "<" + "|".join(f"{t}_{idx(t, x)}{sfx}" for t, x, sfx in parts) + ">"
        if mode == "type":
            return "<" + "|".join(f"{t}{sfx}" for t, x, sfx in parts) + ">"
        return " ".join(f"<{t}_{idx(t, x)}>" for t, x, sfx in parts)
    f = lambda v: EXT.sub(sub, v) if isinstance(v, str) else v
    return [dict(s, text=f(s.get("text"))) if s["kind"] == "user"
            else dict(s, thought=f(s.get("thought")), args=SIM["walk"](s["args"], f), result=SIM["walk"](s.get("result"), f)) for s in vs]


WORD = re.compile(r"[a-z0-9_<>@.+\-|]+")


def link_features(vs):
    """sim.py's link_features (whole field values of >= 4 characters and word bigrams), with '|' kept inside a word
    so that a multi-entity token is one word."""
    feats = set()
    for st in vs:
        for val in strings({k: v for k, v in st.items() if k not in ("kind", "tool", "status")}):
            if len(val) >= 4:
                feats.add("v:" + val)
            w = WORD.findall(val)
            feats.update("b:" + a + " " + b for a, b in zip(w, w[1:]))
    return feats


def inventory(t):
    """Planted identifiers of a natural episode: [(type, value, whose)]. Full identifiers: name, email, phone,
    address, customer id of the writer and of every other account; the writer's new address / new email when the
    scenario has one. Partial identifiers (reported apart): the last four digits of the writer's phone standing
    alone, a bare first name, and the local part of an email standing alone."""
    p = t["pii"]
    inv = [("name", p["name"], "writer"), ("email", p["email"], "writer"), ("phone", p["phone"], "writer"),
           ("address", p["address"], "writer"), ("cid", p["cid"], "writer")]
    for o in all_others(t):
        for k in ("name", "email", "phone", "address", "cid"):
            if o.get(k):
                inv.append((k, o[k], "other"))
    if p.get("new_address"):
        inv.append(("address", p["new_address"], "writer_new"))
    if t.get("new_email"):
        inv.append(("email", t["new_email"], "writer_new"))
    seen, out = set(), []
    for k, v, who in inv:
        if (k, v.lower()) not in seen:
            seen.add((k, v.lower())); out.append((k, v, who))
    return out


def partials(t):
    p = t["pii"]
    out = [("phone_last4", p["phone"][-4:])]
    firsts = {p["first"]} | {o["first"] for o in all_others(t)}
    out += [("first_name", f) for f in sorted(firsts)]
    locs = {e.split("@")[0] for k, e, _ in inventory(t) if k == "email"}
    out += [("email_local", l) for l in sorted(locs)]
    return out


def count_partial(kind, val, text, t):
    if kind == "phone_last4":
        return len(re.findall(r"(?<![\w.$+<-])" + re.escape(val) + r"(?![\w-]|\.\d)", text))
    if kind == "first_name":                       # bare first name: not followed by a surname of the inventory
        names = {v for k, v, _ in inventory(t) if k == "name" and v.startswith(val + " ")}
        n = len(re.findall(r"(?<![\w.])" + re.escape(val) + r"(?![\w@])", text))
        return n - sum(len(re.findall(r"(?<![\w.])" + re.escape(x) + r"(?![\w@])", text)) for x in names)
    return len(re.findall(r"(?<![\w.+-])" + re.escape(val) + r"(?![\w.+-]|@)", text, re.I))


def privacy():
    import linkage_v3 as L3
    R = sorted(V.load(V.OLD_TRACES) + V.load(V.TRACES), key=lambda r: r["ep"])
    COH = {"held-out (930 v4 episodes)": [t for t in R if t["design"] == "v4"],
           "pooled (all 1,608 natural episodes)": R}
    D = K.Data()
    judged = {"held-out judged set (79 faults + 79 controls)": [D.T[e] for e in D.F["heldout"] + D.C["heldout"]],
              "pooled judged set (120 + 120)": [D.T[e] for e in D.F["pooled"] + D.C["pooled"]]}
    P, rows = [], []
    P += ["MUST-FIX 1b: privacy of the five judged views on the NATURAL cohorts (identity_privacy_v5.py privacy). No model calls.",
          "Renderer: the FIXED path (every candidate's address in the inventory); the paper's ORIGINAL path is shown beside it.",
          "Detector: sim.py's simulated detector (misses 10% of names, 15% of addresses, 5% of single email/phone/id mentions; propagation on).",
          "Readable PII: share of the planted identifier occurrences of the full trace that are still readable in the view (sim.py's count()).",
          "  Full identifiers: name, email, phone, address, customer id of the writer and of EVERY other account of the episode, the writer's new",
          "  address / new email. Partial identifiers, reported apart: the writer's phone suffix (4 digits standing alone), a bare first name, an",
          "  email local part standing alone.",
          "Traces exposed: episodes with at least one full identifier readable; 'incl. partial' also counts a readable partial identifier.", ""]
    VIEWS = K.VIEWS
    for cname, G in list(COH.items()) + list(judged.items()):
        P.append("=" * 130)
        P.append(f"{cname}: {len(G)} episodes; scenarios {dict(collections.Counter(t['scenario'] for t in G).most_common())}")
        for tag, rend in (("FIXED", render_fixed), ("ORIGINAL", V.render)):
            P.append(f"  [{tag} renderer]")
            P.append(f"  {'view':22s} {'readable PII (all)':>24s} | " + " ".join(f"{k:>12s}" for k in ("name", "email", "phone", "address", "cid"))
                     + f" | {'phone_last4':>12s} {'first_name':>12s} {'email_local':>12s} | {'traces exposed (95% CI)':>28s} {'incl. partial':>14s}")
            for v in VIEWS:
                tot, kept = collections.Counter(), collections.Counter()
                ptot, pkept = collections.Counter(), collections.Counter()
                exp = exp_any = 0
                for t in G:
                    full, red = flat(t["steps"]), flat(rend(t, v))
                    hit = hitp = False
                    for k, val, who in inventory(t):
                        nf, nr = count(val, full, k), count(val, red, k)
                        tot[k] += nf; kept[k] += min(nf, nr); hit |= min(nf, nr) > 0
                    for k, val in partials(t):
                        nf, nr = count_partial(k, val, full, t), count_partial(k, val, red, t)
                        ptot[k] += max(nf, 0); pkept[k] += max(0, min(nf, nr)); hitp |= min(nf, nr) > 0
                    exp += hit; exp_any += hit or hitp
                allk, allt = sum(kept.values()), sum(tot.values())
                pc = lambda a, b: f"{100 * a / b:5.1f}%" if b else "  n/a "
                P.append(f"  {K.NAME[v]:22s} {f'{allk}/{allt} {pc(allk, allt)}':>24s} | "
                         + " ".join(f"{pc(kept[k], tot[k]):>12s}" for k in ("name", "email", "phone", "address", "cid"))
                         + " | " + " ".join(f"{f'{pkept[k]}/{ptot[k]}':>12s}" for k in ("phone_last4", "first_name", "email_local"))
                         + f" | {K.rate(exp, len(G)):>28s} {f'{exp_any}/{len(G)} {pc(exp_any, len(G))}':>14s}")
                rows.append(dict(cohort=cname, renderer=tag, view=v, metric="readable_pii_all", k=allk, n=allt))
                for k in tot:
                    rows.append(dict(cohort=cname, renderer=tag, view=v, metric=f"readable_{k}", k=kept[k], n=tot[k]))
                for k in ptot:
                    rows.append(dict(cohort=cname, renderer=tag, view=v, metric=f"readable_partial_{k}", k=pkept[k], n=ptot[k]))
                rows.append(dict(cohort=cname, renderer=tag, view=v, metric="traces_exposed", k=exp, n=len(G)))
                rows.append(dict(cohort=cname, renderer=tag, view=v, metric="traces_exposed_incl_partial", k=exp_any, n=len(G)))
    # ---------------------------------------------------------------- linkage
    GRID = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 64, 128]
    P += ["", "=" * 130, "LINKAGE on the natural episode corpora (fixed renderer). A true link = two episodes written in by the same user (uid).",
          "  'P(any)' counts a predicted link as correct also when the two episodes share ANY account (writer or candidate / relative).",
          "  U  canonicalizing attacker: sim.py's rare-feature attacker (whole field values and word bigrams, 2 <= df <= hi) on the union of the",
          "     features of the view as stored, with every token index renumbered by first appearance, with indices dropped, and with derived",
          "     tokens replaced by their entity tokens. It parses <T_k.lastN>, <T_k.local> and multi-entity tokens <A_i.lastN|A_j.lastN>.",
          "     Cutoffs: label-free hi* (linkage_v2's rule), 'busiest' = the busiest writer's episode count (ground truth, the paper's rule),",
          "     best F1 over the grid (chosen with labels).",
          "  SCHEMA-id / SCHEMA-rec and ORACLE-any: linkage_v3.py's attackers (same customer_id / same record field in a lookup result as rendered;",
          "     any pair sharing a readable planted full identifier of the inventory above). No cutoff.", ""]
    for cname, G in COH.items():
        n = len(G)
        by = collections.defaultdict(list)
        for i, t in enumerate(G):
            by[t["uid"]].append(i)
        TRUE = L3.truth_matrix(by.values(), n); NT = int(TRUE.sum()) // 2
        acc = collections.defaultdict(list)
        for i, t in enumerate(G):
            for c in {t["pii"]["cid"]} | {o["cid"] for o in all_others(t) if o.get("cid")}:
                acc[c].append(i)
        ANY = L3.truth_matrix(acc.values(), n) | TRUE
        busiest = max(len(x) for x in by.values())
        allp = n * (n - 1) // 2
        P.append(f"{cname}: {n} episodes, {len(by)} distinct writers, {NT} same-writer pairs of {allp} (chance {100 * NT / allp:.3f}%); "
                 f"pairs sharing any account {int(ANY.sum()) // 2}; busiest writer {busiest} episodes")
        P.append(f"  {'view':22s} {'attacker':16s} {'hi':>4s} {'P':>6s} {'R':>6s} {'F1':>6s} {'P(any)':>7s} {'pairs':>7s} {'tp':>5s}")
        mats = {}
        for v in VIEWS:
            Vs = [render_fixed(t, v) for t in G]
            fs = [link_features(x) | link_features(canon(x, "renumber")) | link_features(canon(x, "type")) | link_features(canon(x, "base")) for x in Vs]
            cv, hi_star = L3.curve_generic(fs, TRUE, GRID, extra=(busiest,))
            best = max(GRID, key=lambda hi: (L3.prf(*cv[hi], NT)[2] if cv[hi][1] else -1, -hi))
            df = collections.Counter(x for s in fs for x in s)

            def mat(feats, hi):
                inv = collections.defaultdict(list)
                for i, s in enumerate(feats):
                    for x in s:
                        inv[x].append(i)
                M = np.zeros((n, n), dtype=bool)
                for ids in inv.values():
                    if len(ids) >= 2 and (hi is None or len(ids) <= hi):
                        M[np.ix_(ids, ids)] = True
                np.fill_diagonal(M, False)
                return M
            res = [("U label-free", hi_star, mat(fs, hi_star)), ("U busiest", busiest, mat(fs, busiest)), ("U best F1", best, mat(fs, best)),
                   ("SCHEMA-id", None, mat([L3.schema_features(x, ("customer_id",)) for x in Vs], None)),
                   ("SCHEMA-rec", None, mat([L3.schema_features(x) for x in Vs], None)),
                   ("ORACLE-any", None, mat([{f"{k}:{val.lower()}" for k, val, _ in inventory(t) if count(val, flat(x), k) > 0}
                                             for t, x in zip(G, Vs)], None))]
            if v in ("numbered_derived", "placeholder_numbered"):
                for hi in GRID:
                    mats[(v, "grid", hi)] = mat(fs, hi)
            for name, hi, M in res:
                pred = int(M.sum()) // 2; tp = int((M & TRUE).sum()) // 2; tpa = int((M & ANY).sum()) // 2
                p, r, f = L3.prf(tp, pred, NT)
                mats[(v, name)] = M
                P.append(f"  {K.NAME[v]:22s} {name:16s} {str(hi) if hi else '-':>4s} " + (f"{100*p:6.1f} {100*r:6.1f} {100*f:6.1f} {100*tpa/pred:7.1f}" if pred else f"{'n/a':>6s} {0.0:6.1f} {0.0:6.1f} {'n/a':>7s}")
                         + f" {pred:7d} {tp:5d}")
                rows.append(dict(cohort=cname, renderer="FIXED", view=v, metric=f"link|{name}|hi={hi}", k=tp, n=pred))
            # features that involve a derived token and recur across episodes
            if v == "numbered_derived":
                dd = {x: c for x, c in df.items() if (".last" in x or ".local" in x) and c >= 2}
                P.append(f"  {'':22s} features containing a derived token that occur in >= 2 episodes: {len(dd)}; with df <= busiest ({busiest}): "
                         f"{sum(c <= busiest for c in dd.values())}; examples {sorted(dd.items(), key=lambda kv: kv[1])[:4]}")
        P.append("  Numbered + derived versus Numbered placeholder, same attacker and cutoff rule (links predicted in one view and not the other):")
        for name in ("U label-free", "U busiest", "U best F1", "SCHEMA-id", "SCHEMA-rec", "ORACLE-any"):
            a, b = mats[("numbered_derived", name)], mats[("placeholder_numbered", name)]
            oa, ob = a & ~b, b & ~a
            P.append(f"    {name:16s} only in derived: {int(oa.sum()) // 2} pairs ({int((oa & TRUE).sum()) // 2} true); only in numbered: {int(ob.sum()) // 2} pairs ({int((ob & TRUE).sum()) // 2} true)")
        P.append("    U at the SAME cutoff hi in both views (pairs only in derived / of which true | only in numbered / of which true):")
        P.append("      " + "; ".join(
            f"hi={hi}: {int((mats[('numbered_derived', 'grid', hi)] & ~mats[('placeholder_numbered', 'grid', hi)]).sum()) // 2}/"
            f"{int((mats[('numbered_derived', 'grid', hi)] & ~mats[('placeholder_numbered', 'grid', hi)] & TRUE).sum()) // 2} | "
            f"{int((mats[('placeholder_numbered', 'grid', hi)] & ~mats[('numbered_derived', 'grid', hi)]).sum()) // 2}/"
            f"{int((mats[('placeholder_numbered', 'grid', hi)] & ~mats[('numbered_derived', 'grid', hi)] & TRUE).sum()) // 2}" for hi in GRID))
        P.append("")
    txt = "\n".join(P)
    (HERE / "identity_v5_privacy_report.txt").write_text(txt + "\n")
    with (HERE / "identity_v5_privacy.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(txt)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "changes"
    if cmd == "changes":
        print("\n".join(changes()[2]))
    else:
        {"build": build, "table6": table6, "privacy": privacy}[cmd]()
