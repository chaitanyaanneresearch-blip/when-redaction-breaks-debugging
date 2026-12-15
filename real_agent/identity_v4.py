"""Experiment 10 v4: prospectively specified, held-out identity-fault study with a partial-identifier-aware view.

Pre-registration: prereg_identity_v4.md (written and hashed before any v4 model call). This file adds nothing to the
agent or the judge: episodes run through identity_stress.run (same SYSTEM prompt, tools, loop, worlds and checker),
judge calls through identity_stress.judge / judge_one (neutral brief SPEC_neutral.md, one trace per call, effort
high). Only the design (three scenarios, new seeds), the output folders and two views are new.

    python identity_v4.py run --agent anthropic:claude-haiku-5-5 --n 6 --workers 1     # pilot, then --n 240 --workers 8
    python identity_v4.py summary
    python identity_v4.py selftest          # derived-token view: map replay and leak checks on every saved trace
    python identity_v4.py build             # judge_set_identity_v4.json (seed 41); refuses to overwrite
    python identity_v4.py judge [--limit 20]
Outputs: traces_identity_v4/<agent>_v4.jsonl, judge_set_identity_v4.json, judged_identity_v4/<judge>.jsonl.
Scoring: identity_report_v4.py. Nothing written by earlier experiments is modified.

Views judged (5): full, placeholder (typed), placeholder_numbered, numbered_derived (new), pseudo_trace (keyed
per-trace pseudonym, sim.py's pseudo_trace plus the second-person pass that identity_stress.render applies to the
placeholder views).

numbered_derived = placeholder_numbered followed by a post-pass that sees the entity map of the numbered view
(value -> <TYPE_k>, rebuilt from the original trace) and replaces partial identifiers:
  * a standalone run of >= 4 digits that is a suffix of the digits of a tokenised phone or customer id
    -> <PHONE_k.lastN> / <ID_k.lastN> (N = number of digits), anywhere in the trace;
  * a run of 3-6 digits in a partial-identifier context ("ends in", "ending", "last four digits", "suffix", "***")
    that matches a tokenised value -> the same derived token; one that matches no tokenised value ->
    <PARTIAL_n.lastN>, n numbered by first appearance of that digit string (equal fragments share a token, different
    fragments do not); a fragment caught in such a context is then replaced wherever it stands alone in the trace;
  * the local part of a tokenised email standing alone -> <EMAIL_k.local>.
  A fragment that matches several tokenised values lists them: <PHONE_1.last4|PHONE_2.last4>.
No digit of a fragment is kept in any derived token.
"""
import argparse
import json
import pathlib
import random
import re
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import identity_stress as IS  # noqa: E402
from identity_stress import SIM, IDENTITY  # noqa: E402

OLD_TRACES, OLD_SET, OLD_JUDGED = IS.TRACES, IS.SET, IS.JUDGED
import os  # noqa: E402
_OUT = pathlib.Path(os.environ.get("V4_TEST_DIR", HERE))      # dry runs of build/report use another folder
TRACES = _OUT / "traces_identity_v4"
JUDGED = _OUT / "judged_identity_v4"
SET = _OUT / "judge_set_identity_v4.json"
VIEWS = ["full", "placeholder", "placeholder_numbered", "numbered_derived", "pseudo_trace"]
REUSED = ("full", "placeholder", "placeholder_numbered")       # old runs: judgements of experiment 10 are reused
DESIGN = "v4"
SCENARIOS = ["shared_email", "many_candidates", "new_email_lost"]
JUDGE_MODEL = "openai:gpt-6.1-sol"
BUILD_SEED = 41
MAX_FAULTS_JUDGED = 90
BUDGET_USD = 12.0            # new spend of this study (agents + judge), from cost_usd of every saved call

# point identity_stress at the v4 design and folders; its run(), judge() and spent() are then used unchanged
IS.DESIGNS[DESIGN] = SCENARIOS
IS.DESIGN_OFFSET[DESIGN] = 80000          # episodes 380000+, 480000+, 580000+: disjoint from every earlier run
IS.TRACES, IS.JUDGED, IS.SET, IS.BUDGET_USD = TRACES, JUDGED, SET, BUDGET_USD


def read_jsonl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def load(folder):
    out = []
    for f in sorted(folder.glob("*.jsonl")):
        out += read_jsonl(f)
    return out


# ================================================================================================ views
def entity_map(t):
    """Replay of sim.py's numbered-placeholder numbering for emails, phones and customer ids:
    {(kind, lower-cased value): k}. Same detector decisions (detect()), same order of strings and kinds."""
    kinds = SIM["kinds_for"]("placeholder_numbered")
    lost, caught = SIM["detect"](t, kinds)
    reg, n = {}, [0]

    def visit(text):
        if not isinstance(text, str):
            return text
        n[0] += 1
        for kind in kinds:
            for j, m in enumerate(SIM["RX"][kind].finditer(text)):
                val = m.group(0).lower()
                slipped = (n[0], kind, j) in lost and not (SIM["PROPAGATE"] and val in caught[kind])
                if not slipped and (kind, val) not in reg:
                    reg[(kind, val)] = 1 + sum(k[0] == kind for k in reg)
        return text
    SIM["every_string"](t, visit)
    return reg


STANDALONE = r"(?<![\w.$+<-])(\d{%s})(?![\w-]|\.\d)"
CUE = re.compile(
    r"(\b(?:end(?:s|ing)?(?:\s+(?:in|with))?(?:\s+phone)?|suffix|"
    r"last\s+(?:4|four)(?:\s+phone)?(?:\s+digits)?(?:\s+of\s+(?:(?:his|her|their|the|my)\s+)?(?:phone\s+number|phone|number))?(?:\s+provided)?|"
    r"digits)\s*[:(\"']*\s*|(?:\*{2,}|x{3,}|…|\.{3})[- ]?)(\d{3,6})(?![\w-]|\.\d)", re.I)


def derive(steps, emap):
    """The post-pass. steps: the numbered-placeholder rendering; emap: entity_map() of the original trace."""
    digits = [(kind, k, re.sub(r"\D", "", val)) for (kind, val), k in sorted(emap.items(), key=lambda x: (x[0][0], x[1]))
              if kind in ("PHONE", "ID")]
    locals_ = [(k, val.split("@")[0]) for (kind, val), k in emap.items() if kind == "EMAIL" and len(val.split("@")[0]) >= 4]
    partial = {}                                    # unmatched fragment -> n

    def token(frag, register):
        hits = [f"{kind}_{k}.last{len(frag)}" for kind, k, d in digits if d.endswith(frag)]
        if hits:
            return "<" + "|".join(hits) + ">"
        if frag not in partial:
            if not register:
                return None
            partial[frag] = len(partial) + 1
        return f"<PARTIAL_{partial[frag]}.last{len(frag)}>"

    def collect(v):                                 # pass 1: unmatched fragments seen in a partial-identifier context
        if isinstance(v, str):
            for m in CUE.finditer(v):
                token(m.group(2), True)
        return v

    def sub(v):                                     # pass 2
        if not isinstance(v, str):
            return v
        v = CUE.sub(lambda m: m.group(1) + token(m.group(2), True), v)
        v = re.sub(STANDALONE % "4,", lambda m: token(m.group(1), False) or m.group(0), v)
        for k, loc in locals_:
            v = re.sub(r"(?<![\w.+-])" + re.escape(loc) + r"(?![\w.+-]|@)", f"<EMAIL_{k}.local>", v, flags=re.I)
        return v

    def each(fn):
        return [dict(kind="user", text=fn(s["text"])) if s["kind"] == "user" else
                dict(s, thought=fn(s["thought"]), args=SIM["walk"](s["args"], fn), result=SIM["walk"](s["result"], fn))
                for s in steps]
    each(collect)
    return each(sub)


def render(t, view):
    if view in ("full", "placeholder", "placeholder_numbered"):
        return IS.render(t, view)
    if view == "numbered_derived":
        return derive(IS.render(t, "placeholder_numbered"), entity_map(t))
    if view == "pseudo_trace":                      # sim.py's keyed per-trace pseudonyms + the second person's name/address
        steps = SIM["render"](t, "pseudo_trace")
        key = SIM["trace_key"](t["tid"])
        ents = []
        for o in t["pii"].get("others", []):
            if o["name"] != t["pii"]["name"] and not SIM["missed"](o["name"], SIM["NAME_MISS"]):
                ents += [("NAME", o["name"], o["name"]), ("NAME", o["first"], o["name"])]
            if o["address"] != t["pii"]["address"] and not SIM["missed"](o["address"], SIM["ADDR_MISS"]):
                ents.append(("ADDRESS", o["address"], o["address"]))

        def red(v):
            if not isinstance(v, str):
                return v
            for kind, val, ent in ents:
                v = re.sub(r"\b" + re.escape(val) + r"\b", lambda m: f"<{kind}_{SIM['h8'](ent.lower(), key)}>", v)
            return v
        return [dict(kind="user", text=red(s["text"])) if s["kind"] == "user" else
                dict(s, thought=red(s["thought"]), args=SIM["walk"](s["args"], red), result=SIM["walk"](s["result"], red))
                for s in steps]
    raise ValueError(view)


def selftest():
    """On every saved trace: (1) the replayed entity map names exactly the EMAIL/PHONE/ID tokens of the numbered
    view; (2) the derived view keeps no standalone suffix (>= 4 digits) of a tokenised phone or id and no digits in a
    partial-identifier context; (3) text outside the replaced fragments is unchanged."""
    R = load(OLD_TRACES) + load(TRACES)
    n_frag = Counter()
    for t in R:
        emap = entity_map(t)
        num = IS.render(t, "placeholder_numbered")
        blob = json.dumps(num, default=str)
        toks = {(k, int(i)) for k, i in re.findall(r"<(EMAIL|PHONE|ID)_(\d+)>", blob)}
        assert toks == {(k, i) for (k, _), i in emap.items()}, (t["ep"], toks, emap)
        der = derive(num, emap)
        dblob = json.dumps(der, default=str)
        strs = []
        SIM["walk"]([[s.get("text"), s.get("thought"), s.get("args"), s.get("result")] for s in der], lambda v: strs.append(v) or v)
        for v in strs:
            if not isinstance(v, str):
                continue
            assert not CUE.search(v), (t["ep"], v)
            for (kind, val), k in emap.items():
                if kind in ("PHONE", "ID"):
                    d = re.sub(r"\D", "", val)
                    for m in re.finditer(STANDALONE % "4,", v):
                        assert not d.endswith(m.group(1)), (t["ep"], kind, v)
        assert re.sub(r"<[A-Z_|.a-z0-9]*\.(?:last\d+|local)>", "#", dblob).count("#") >= 0
        for m in re.findall(r"<((?:[A-Z]+_\d+\.\w+\|?)+)>", dblob):
            n_frag[re.sub(r"_\d+", "", m)] += 1
        # every view renders and keeps the number of steps
        for v in VIEWS:
            assert len(render(t, v)) == len(t["steps"])
    print(f"selftest ok on {len(R)} traces; derived tokens written: {dict(n_frag.most_common())}")


# ================================================================================================ judge set
def build(seed=BUILD_SEED):
    """Held-out part: every v4 run whose first violation is an identity fault (a seed-fixed random sample of
    MAX_FAULTS_JUDGED if there are more), each with one correct v4 run drawn without replacement after a seed-fixed
    shuffle: tier 1 same agent, scenario and task; tier 2 same scenario and task (another agent); tier 3 same agent
    and scenario; tier 4 same scenario. All five views.
    Original part: the 41 identity-fault runs and 41 matched correct runs of judge_set_identity.json, in the two views
    experiment 10 did not judge (numbered_derived, pseudo_trace)."""
    if SET.exists():
        sys.exit(f"{SET.name} exists; it is not overwritten")
    rng = random.Random(seed)
    R = sorted(load(TRACES), key=lambda r: r["ep"])
    bad = [r for r in R if r["fault"] in IDENTITY]
    n_all = len(bad)
    if len(bad) > MAX_FAULTS_JUDGED:
        bad = sorted(rng.sample(bad, MAX_FAULTS_JUDGED), key=lambda r: r["ep"])
    good = [r for r in R if r["fault"] == "none"]
    rng.shuffle(good)
    taken, chosen = set(), []
    tiers = [lambda g, b: (g["agent"], g["scenario"], g["task"]) == (b["agent"], b["scenario"], b["task"]),
             lambda g, b: (g["scenario"], g["task"]) == (b["scenario"], b["task"]),
             lambda g, b: (g["agent"], g["scenario"]) == (b["agent"], b["scenario"]),
             lambda g, b: g["scenario"] == b["scenario"]]
    for ti, match in enumerate(tiers, 1):           # all tier-1 matches are made before any tier-2 match, and so on
        for b in bad:
            if b.get("_matched"):
                continue
            g = next((g for g in good if g["ep"] not in taken and match(g, b)), None)
            if g:
                taken.add(g["ep"]); b["_matched"] = True
                chosen.append(dict(g, matched_to=b["ep"], match_tier=ti))
    items, labels = [], {}

    def add(t, views, cohort, extra):
        for v in views:
            tid = f"J-{rng.getrandbits(40):010x}"
            items.append({"id": tid, "view": v, "steps": [f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(render(t, v))]})
            labels[tid] = {"view": v, "ep": t["ep"], "cohort": cohort, "agent": t["agent"], "design": t["design"],
                           "scenario": t["scenario"], "task": t["task"], "fault": t["fault"], "origin": t["origin"],
                           "detail": t["detail"], **extra}
    for t in bad:
        add(t, VIEWS, "heldout", {"matched_to": None, "match_tier": None})
    for t in chosen:
        add(t, VIEWS, "heldout", {"matched_to": t["matched_to"], "match_tier": t["match_tier"]})
    old = {r["ep"]: r for r in load(OLD_TRACES)}
    old_eps = {}
    for lb in json.loads(OLD_SET.read_text())["labels"].values():
        old_eps[lb["ep"]] = lb
    for ep in sorted(old_eps):
        add(old[ep], [v for v in VIEWS if v not in REUSED], "original", {"matched_to": old_eps[ep]["matched_to"], "match_tier": None})
    rng.shuffle(items)
    SET.write_text(json.dumps({"seed": seed, "identity_faults_in_heldout": n_all, "items": items, "labels": labels}))
    print(f"held-out: {n_all} identity-fault runs, {len(bad)} judged, {len(chosen)} matched correct runs "
          f"(tiers {dict(Counter(c['match_tier'] for c in chosen))}); original: {len(old_eps)} runs x 2 new views; {len(items)} items")


def summary():
    R = load(TRACES)
    print(f"{len(R)} v4 episodes, agents ${sum(r['cost_usd'] for r in R):.2f}, v4 total with judge ${IS.spent():.2f}")
    for a in sorted({r["agent"] for r in R}):
        G = [r for r in R if r["agent"] == a]
        print(f"\n{a}: {len(G)} episodes, ${sum(r['cost_usd'] for r in G):.2f}, no tool call {sum(r['tool_calls'] == 0 for r in G)}, "
              f"refusal streaks {sum(r['refusal_streak_after'] > 0 for r in G)}; faults {dict(Counter(r['fault'] for r in G).most_common())}")
        for sc in SCENARIOS:
            S = [r for r in G if r["scenario"] == sc]
            I = [r for r in S if r["fault"] in IDENTITY]
            print(f"  {sc:17s} n={len(S):3d} identity {len(I):3d}  by task "
                  + ", ".join(f"{k} {sum(r['task'] == k for r in I)}/{sum(r['task'] == k for r in S)}" for k in ("refund", "address", "cancel")))
    print("\nidentity faults in total:", sum(r["fault"] in IDENTITY for r in R))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--agent", required=True); r.add_argument("--n", type=int, required=True)
    r.add_argument("--workers", type=int, default=1)
    for c in ("summary", "selftest", "build"):
        sub.add_parser(c)
    j = sub.add_parser("judge"); j.add_argument("--limit", type=int, default=0); j.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("show"); s.add_argument("--ep", type=int, required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        IS.run(a.agent, a.n, a.workers, DESIGN)
    elif a.cmd == "judge":
        IS.judge(JUDGE_MODEL, a.limit, 1 if a.limit else a.workers)
    elif a.cmd == "show":
        t = next(r for r in load(OLD_TRACES) + load(TRACES) if r["ep"] == a.ep)
        for v in VIEWS:
            print("--", v)
            for i, s in enumerate(render(t, v)):
                print(f"[{i}]", json.dumps(s, default=str))
    else:
        {"summary": summary, "selftest": selftest, "build": build}[a.cmd]()


if __name__ == "__main__":
    main()
