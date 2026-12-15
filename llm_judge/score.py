"""Score the LLM-judge experiment.  Usage: python3 -I score.py <ROOT> <labels.json> <outdir>
ROOT holds syn/<view>/batch*/output.json and real/<view>/batch*/output.json."""
import json, sys, glob, os, math, random, csv
from collections import defaultdict

ROOT, LABELS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
L = json.load(open(LABELS))
rng = random.Random(1)


def load(kind):
    ans = {}
    for f in sorted(glob.glob(f"{ROOT}/{kind}/*/batch*/output.json")):
        for a in json.load(open(f)):
            ans[a["id"]] = a
    return ans


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    """Exact two-sided binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_diff(xs, ys, B=10000):
    """Paired bootstrap CI for mean(ys) - mean(xs), in points."""
    n = len(xs)
    d = [y - x for x, y in zip(xs, ys)]
    means = []
    for _ in range(B):
        means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return 100 * sum(d) / n, 100 * means[int(0.025 * B)], 100 * means[int(0.975 * B)]


def pct(k, n):
    return f"{100 * k / n:5.1f}" if n else "  n/a"


# ---------------------------------------------------------------- synthetic
syn = load("syn")
lab = L["synthetic"]
missing = [r for r in lab if r not in syn]
print(f"synthetic: {len(syn)} answers, {len(missing)} missing")
VIEWS = ["full", "placeholder", "placeholder_numbered", "field_hash", "metadata_only"]
NAME = {"full": "Full", "placeholder": "Typed placeholder", "placeholder_numbered": "Numbered placeholder",
        "field_hash": "Field hash (trace key)", "metadata_only": "Metadata only"}
FAMS = ["structural", "content", "identity"]
per = defaultdict(dict)  # view -> tid -> dict
for rid, lb in lab.items():
    a = syn.get(rid, {})
    flagged = bool(a.get("fault_present"))
    faulty = lb["fault"] != "none"
    step_ok = flagged and faulty and a.get("origin_step") == lb["origin"]
    type_ok = flagged and faulty and a.get("fault_type") == lb["fault"]
    per[lb["view"]][lb["tid"]] = dict(faulty=faulty, flagged=flagged, loc=step_ok, typ=type_ok,
                                      family=lb["family"], fault=lb["fault"],
                                      said=a.get("fault_type"), step=a.get("origin_step"), origin=lb["origin"])

rows = []
print("\nSYNTHETIC  (n faulty / n correct per view)")
print(f"{'view':24s} flagged  localized (95% CI)     type ok  false alarms   " + "  ".join(f"{f[:6]:>6s}" for f in FAMS))
for v in VIEWS:
    P = per[v]
    F = [x for x in P.values() if x["faulty"]]
    C = [x for x in P.values() if not x["faulty"]]
    k = sum(x["loc"] for x in F)
    lo, hi = wilson(k, len(F))
    fa = sum(x["flagged"] for x in C)
    fam = {f: (sum(x["loc"] for x in F if x["family"] == f), sum(1 for x in F if x["family"] == f)) for f in FAMS}
    print(f"{NAME[v]:24s} {pct(sum(x['flagged'] for x in F), len(F))}    {pct(k, len(F))} ({100*lo:4.1f}-{100*hi:4.1f})       "
          f"{pct(sum(x['typ'] for x in F), len(F))}    {fa}/{len(C)}          " + "  ".join(pct(*fam[f]) for f in FAMS))
    rows.append(dict(view=NAME[v], n_faulty=len(F), n_correct=len(C),
                     flagged=round(100 * sum(x["flagged"] for x in F) / len(F), 1),
                     localized=round(100 * k / len(F), 1), ci_lo=round(100 * lo, 1), ci_hi=round(100 * hi, 1),
                     type_correct=round(100 * sum(x["typ"] for x in F) / len(F), 1),
                     false_alarms=fa, false_alarm_pct=round(100 * fa / len(C), 1),
                     **{f: round(100 * fam[f][0] / fam[f][1], 1) for f in FAMS},
                     **{f"n_{f}": fam[f][1] for f in FAMS}))
with open(f"{OUT}/llm_synthetic_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

print("\nPer fault type, localized (n=10 each)")
FAULTS = ["tool_error", "loop", "skipped_check", "wrong_amount", "ignored_tool_output", "wrong_entity", "wrong_recipient"]
print(f"{'fault':22s}" + "".join(f"{NAME[v][:14]:>16s}" for v in VIEWS))
frows = []
for f in FAULTS:
    cells = []
    for v in VIEWS:
        xs = [x for x in per[v].values() if x["fault"] == f]
        cells.append((sum(x["loc"] for x in xs), len(xs)))
    print(f"{f:22s}" + "".join(f"{k:>13d}/{n}" for k, n in cells))
    frows.append(dict(fault=f, **{NAME[v]: k for v, (k, n) in zip(VIEWS, cells)}, n=cells[0][1]))
with open(f"{OUT}/llm_synthetic_by_fault.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(frows[0]))
    w.writeheader(); w.writerows(frows)

print("\nPaired comparisons on the same 70 faulty traces (localized), view vs full and numbered vs typed")
prows = []
def paired(a, b, label):
    tids = sorted(t for t in per[a] if per[a][t]["faulty"])
    xa = [int(per[a][t]["loc"]) for t in tids]
    xb = [int(per[b][t]["loc"]) for t in tids]
    bb = sum(1 for x, y in zip(xa, xb) if x and not y)
    cc = sum(1 for x, y in zip(xa, xb) if y and not x)
    d, lo, hi = boot_diff(xa, xb)
    p = mcnemar(bb, cc)
    print(f"{label:44s} diff {d:+6.1f} pts  95% CI [{lo:+6.1f}, {hi:+6.1f}]  only-first {bb:2d}  only-second {cc:2d}  McNemar p={p:.4g}")
    prows.append(dict(comparison=label, diff_points=round(d, 1), ci_lo=round(lo, 1), ci_hi=round(hi, 1),
                      first_only=bb, second_only=cc, mcnemar_p=float(f"{p:.4g}")))
for v in VIEWS[1:]:
    paired("full", v, f"{NAME[v]} minus Full")
paired("placeholder", "placeholder_numbered", "Numbered minus Typed placeholder")
paired("placeholder_numbered", "field_hash", "Field hash minus Numbered placeholder")
with open(f"{OUT}/llm_synthetic_paired.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(prows[0]))
    w.writeheader(); w.writerows(prows)

print("\nMisses (faulty traces not localized), by view: fault -> what the judge said")
for v in VIEWS:
    miss = defaultdict(int)
    for x in per[v].values():
        if x["faulty"] and not x["loc"]:
            said = "not flagged" if not x["flagged"] else (f"{x['said']}" + ("" if x["step"] == x["origin"] else " (wrong step)"))
            miss[(x["fault"], said)] += 1
    print(" ", NAME[v], dict(sorted(((f"{a} -> {b}"), n) for (a, b), n in miss.items())))
    fa = [(x["said"]) for x in per[v].values() if not x["faulty"] and x["flagged"]]
    if fa:
        print("     false alarms said:", fa)

# ---------------------------------------------------------------- real
real = load("real")
lab = L["real"]
if real:
    missing = [r for r in lab if r not in real]
    print(f"\nreal: {len(real)} answers, {len(missing)} missing")
    RV = ["full", "typed", "numbered"]
    RN = {"full": "Full", "typed": "Typed placeholder", "numbered": "Numbered placeholder"}
    rper = defaultdict(dict)
    ENT = defaultdict(int)          # entities replaced per trace (the full view replaces none, so take the max over views)
    for lb in lab.values():
        k = lb["file"] + "|" + lb["subset"]; ENT[k] = max(ENT[k], lb["n_entities"])
    for rid, lb in lab.items():
        a = real.get(rid)
        if a is None:
            continue
        try:
            st = int(a.get("step"))
        except (TypeError, ValueError):
            st = None
        rper[lb["view"]][lb["file"] + "|" + lb["subset"]] = dict(
            agent=int(str(a.get("agent")) == lb["agent"]), step=int(st == int(lb["step"])),
            near=int(st is not None and abs(st - int(lb["step"])) <= 1),
            ent=ENT[lb["file"] + "|" + lb["subset"]], n_steps=lb["n_steps"], n_agents=len(lb["agents"]))
    rrows = []
    print(f"{'view':22s}   n  agent acc (95% CI)     step acc (95% CI)     step within 1")
    for v in RV:
        X = list(rper[v].values())
        n = len(X)
        ka, ks, kn = sum(x["agent"] for x in X), sum(x["step"] for x in X), sum(x["near"] for x in X)
        la, ha = wilson(ka, n); ls, hs = wilson(ks, n)
        print(f"{RN[v]:22s} {n:3d}  {pct(ka, n)} ({100*la:4.1f}-{100*ha:4.1f})    {pct(ks, n)} ({100*ls:4.1f}-{100*hs:4.1f})    {pct(kn, n)}")
        rrows.append(dict(view=RN[v], n=n, agent_acc=round(100 * ka / n, 1), agent_lo=round(100 * la, 1), agent_hi=round(100 * ha, 1),
                          step_acc=round(100 * ks / n, 1), step_lo=round(100 * ls, 1), step_hi=round(100 * hs, 1),
                          step_within_1=round(100 * kn / n, 1)))
    with open(f"{OUT}/llm_real_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rrows[0]))
        w.writeheader(); w.writerows(rrows)
    keys = sorted(set.intersection(*[set(rper[v]) for v in RV]))
    X = rper["full"][keys[0]]
    print(f"chance: agent {100*sum(1/rper['full'][k]['n_agents'] for k in keys)/len(keys):.1f}%, "
          f"step {100*sum(1/rper['full'][k]['n_steps'] for k in keys)/len(keys):.1f}%")
    print("\nPaired (same traces)")
    rp = []
    for metric in ["agent", "step"]:
        for a, b in [("full", "typed"), ("full", "numbered"), ("typed", "numbered")]:
            xa = [rper[a][k][metric] for k in keys]; xb = [rper[b][k][metric] for k in keys]
            bb = sum(1 for x, y in zip(xa, xb) if x and not y); cc = sum(1 for x, y in zip(xa, xb) if y and not x)
            d, lo, hi = boot_diff(xa, xb); p = mcnemar(bb, cc)
            print(f"{metric:5s} {RN[b]:20s} minus {RN[a]:18s} diff {d:+6.1f}  CI [{lo:+6.1f}, {hi:+6.1f}]  discordant {bb}/{cc}  p={p:.3g}")
            rp.append(dict(metric=metric, comparison=f"{RN[b]} minus {RN[a]}", diff_points=round(d, 1), ci_lo=round(lo, 1),
                           ci_hi=round(hi, 1), first_only=bb, second_only=cc, mcnemar_p=float(f"{p:.3g}")))
    with open(f"{OUT}/llm_real_paired.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rp[0]))
        w.writeheader(); w.writerows(rp)
    # entity-heavy subset
    ents = sorted(rper["full"][k]["ent"] for k in keys)
    print(f"\nentities replaced per trace: median {ents[len(ents)//2]}, min {ents[0]}, max {ents[-1]}, total {sum(ents)}")
    for name, sel in [("fewer than 10 entities", lambda e: e < 10), ("10 or more entities", lambda e: e >= 10)]:
        sub = [k for k in keys if sel(rper["full"][k]["ent"])]
        print(f"Traces with {name}: {len(sub)}")
        for v in RV:
            n = len(sub)
            print(f"  {RN[v]:22s} agent {pct(sum(rper[v][k]['agent'] for k in sub), n)}  step {pct(sum(rper[v][k]['step'] for k in sub), n)}")
    for sset in sorted({k.split("|")[1] for k in keys}):
        sub = [k for k in keys if k.endswith("|" + sset)]
        print(f"Subset {sset}: {len(sub)}")
        for v in RV:
            n = len(sub)
            print(f"  {RN[v]:22s} agent {pct(sum(rper[v][k]['agent'] for k in sub), n)}  step {pct(sum(rper[v][k]['step'] for k in sub), n)}")
    # agreement between views
    for a, b in [("full", "typed"), ("full", "numbered")]:
        same = sum(1 for k in keys if rper[a][k]["step"] == rper[b][k]["step"] and rper[a][k]["agent"] == rper[b][k]["agent"])
        print(f"  same correctness pattern {a} vs {b}: {same}/{len(keys)}")

# ---------------------------------------------------------------- repeat run of the full view (test-retest noise)
rr = {}
for f in sorted(glob.glob(f"{ROOT}/rerun/full/batch*/output.json")):
    for a in json.load(open(f)):
        rr[a["id"]] = a
if rr and real:
    A = {rid: real[rid] for rid, lb in L["real"].items() if lb["view"] == "full" and rid in real}
    def ok(a, lb):
        try: st = int(a.get("step"))
        except (TypeError, ValueError): st = None
        return int(str(a.get("agent")) == lb["agent"]), int(st == int(lb["step"]))
    ids = sorted(set(A) & set(rr))
    a1 = [ok(A[i], L["real"][i]) for i in ids]; a2 = [ok(rr[i], L["real"][i]) for i in ids]
    n = len(ids)
    print(f"\nRepeat run of the full view on the same {n} traces")
    print(f"  run 1: agent {pct(sum(x[0] for x in a1), n)}  step {pct(sum(x[1] for x in a1), n)}")
    print(f"  run 2: agent {pct(sum(x[0] for x in a2), n)}  step {pct(sum(x[1] for x in a2), n)}")
    for j, m in enumerate(["agent", "step"]):
        b = sum(1 for x, y in zip(a1, a2) if x[j] and not y[j]); c = sum(1 for x, y in zip(a1, a2) if y[j] and not x[j])
        print(f"  {m}: discordant {b}/{c} (correctness flips between two runs of the same input)")
    same_ans = sum(1 for i in ids if str(A[i].get("agent")) == str(rr[i].get("agent")) and str(A[i].get("step")) == str(rr[i].get("step")))
    print(f"  identical answer (agent and step) in both runs: {same_ans}/{n}")
    with open(f"{OUT}/llm_real_repeat.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "n", "agent_acc", "step_acc"])
        w.writerow(["full run 1", n, round(100 * sum(x[0] for x in a1) / n, 1), round(100 * sum(x[1] for x in a1) / n, 1)])
        w.writerow(["full run 2", n, round(100 * sum(x[0] for x in a2) / n, 1), round(100 * sum(x[1] for x in a2) / n, 1)])

# ---------------------------------------------------------------- probe on the same 90 traces
pf = os.path.join(OUT, "probe_same_traces.json")
if os.path.exists(pf):
    PR = defaultdict(dict)
    for r in json.load(open(pf)):
        faulty = r["fault"] != "none"
        PR[r["view"]][r["tid"]] = dict(faulty=faulty, flagged=r["flagged"], loc=r["flagged"] and faulty and r["pred_step"] == r["origin"], fault=r["fault"])
    print("\nProbe vs LLM judge on the same traces (70 faulty, 20 correct)")
    print(f"{'view':24s} probe loc  LLM loc   both  probe only  LLM only  neither   probe FA  LLM FA   same verdict on all 90")
    crow = []
    for v in VIEWS:
        tids = sorted(t for t in per[v] if per[v][t]["faulty"])
        p = [int(PR[v][t]["loc"]) for t in tids]; l = [int(per[v][t]["loc"]) for t in tids]
        both = sum(a and b for a, b in zip(p, l)); po = sum(a and not b for a, b in zip(p, l)); lo_ = sum(b and not a for a, b in zip(p, l))
        ne = len(tids) - both - po - lo_
        cor = sorted(t for t in per[v] if not per[v][t]["faulty"])
        pfa = sum(PR[v][t]["flagged"] for t in cor); lfa = sum(per[v][t]["flagged"] for t in cor)
        agree = both + ne + sum(1 for t in cor if PR[v][t]["flagged"] == per[v][t]["flagged"])
        print(f"{NAME[v]:24s} {pct(sum(p), len(p))}     {pct(sum(l), len(l))}    {both:3d}   {po:3d}        {lo_:3d}       {ne:3d}       {pfa}/{len(cor)}      {lfa}/{len(cor)}     {agree}/90")
        crow.append(dict(view=NAME[v], probe_localized=round(100 * sum(p) / len(p), 1), llm_localized=round(100 * sum(l) / len(l), 1),
                         both=both, probe_only=po, llm_only=lo_, neither=ne, probe_false_alarms=pfa, llm_false_alarms=lfa, agree_of_90=agree))
        dis = [(PR[v][t]["fault"]) for t in tids if PR[v][t]["loc"] != per[v][t]["loc"]]
        if dis: print("      disagreements on:", dict((f, dis.count(f)) for f in sorted(set(dis))))
    with open(f"{OUT}/probe_vs_llm.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
