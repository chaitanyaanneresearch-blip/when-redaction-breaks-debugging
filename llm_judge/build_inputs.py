"""Build the inputs for the LLM-judge experiment: the same traces rendered under several views,
split into batches, with ids randomised per view so nothing links a trace across views. Labels are
written elsewhere and never placed in a batch directory."""
import io, contextlib, json, os, random, sys, glob, re, collections
import matplotlib; matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("JUDGE_ROOT", os.path.join(HERE, "runs"))          # where batch inputs are written
src = open(os.path.join(HERE, "..", "sim.py")).read()
head = src[:src.index("# %% [markdown]\n# ## 3. Privacy metrics")]
with contextlib.redirect_stdout(io.StringIO()): exec(head)

# ---------------- synthetic: 20 correct + 10 per fault type, 5 views
rnd = random.Random(20261109)
by = collections.defaultdict(list)
for t in corpus: by[t["fault"]].append(t)
sample = rnd.sample(by["none"], 20) + [t for f in FAULTS for t in rnd.sample(by[f], 10)]
SYN_VIEWS = ["full", "placeholder", "placeholder_numbered", "field_hash", "metadata_only"]
labels = {"synthetic": {}, "real": {}}
for v in SYN_VIEWS:
    items = []
    for t in sample:
        rid = "T-" + "".join(rnd.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))
        labels["synthetic"][rid] = dict(view=v, tid=t["tid"], fault=t["fault"], origin=t["origin"], family=FAMILY.get(t["fault"], "none"))
        items.append(dict(id=rid, steps=[f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(render(t, v))]))
    rnd.shuffle(items)
    for b in range(3):
        d = f"{ROOT}/syn/{v}/batch{b}"; os.makedirs(d, exist_ok=True)
        json.dump(dict(view=v, traces=items[b * 30:(b + 1) * 30]), open(f"{d}/input.json", "w"), indent=0)
print("synthetic:", len(sample), "traces x", len(SYN_VIEWS), "views;", collections.Counter(t["fault"] for t in sample))

# ---------------- real: Who&When with a real entity detector (spaCy), typed vs numbered placeholders
import spacy
nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"]); nlp.max_length = 2_000_000
KEEP = {"PERSON": "PERSON", "GPE": "LOCATION", "LOC": "LOCATION", "FAC": "LOCATION", "NORP": "NRP"}
RXS = {"EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w"), "URL": re.compile(r"https?://[^\s\"'<>)\]]+"),
       "PHONE": re.compile(r"(?<!\d)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")}
def load(root=os.environ.get("WHOWHEN_DIR", os.path.join(HERE, "..", "Agents_Failure_Attribution", "Who&When"))):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        hist = [dict(i=i, agent=h.get("name") or h.get("role") or "", content=str(h.get("content", ""))) for i, h in enumerate(d["history"])]
        out.append(dict(file=os.path.basename(f), subset=os.path.basename(os.path.dirname(f)), question=str(d.get("question", "")),
                        truth=str(d.get("ground_truth", "")), history=hist, agent=str(d.get("mistake_agent")), step=str(d.get("mistake_step"))))
    return out
ww = load()
size = lambda t: sum(len(h["content"]) for h in t["history"])
pool = [t for t in ww if size(t) <= 25000 and t["step"].isdigit()]
print("real traces:", len(ww), "| within 25k chars:", len(pool), collections.Counter(t["subset"] for t in pool))
real = rnd.sample(pool, 60)
print("sampled:", collections.Counter(t["subset"] for t in real), "median chars", sorted(size(t) for t in real)[30])

def entities(t):
    """Detect entities message by message, then propagate: every occurrence of a caught string is redacted."""
    found = {}
    texts = [t["question"], t["truth"]] + [h["content"] for h in t["history"]]
    for doc in nlp.pipe(texts, batch_size=8):
        for e in doc.ents:
            s = e.text.strip()
            if e.label_ in KEEP and len(s) >= 3 and not s.isdigit(): found.setdefault(s.lower(), KEEP[e.label_])
    for x in texts:
        for kind, rx in RXS.items():
            for m in rx.finditer(x): found.setdefault(m.group(0).lower(), kind)
    return found
def redact(t, mode):
    if mode == "full": return t["question"], t["truth"], [dict(h) for h in t["history"]], 0
    found = entities(t)
    if not found: return t["question"], t["truth"], [dict(h) for h in t["history"]], 0
    number = {}
    pat = re.compile("|".join(r"(?<!\w)" + re.escape(s) + r"(?!\w)" for s in sorted(found, key=len, reverse=True)), re.I)
    def sub(m):
        s = m.group(0).lower(); kind = found[s]
        if mode == "typed": return f"<{kind}>"
        if s not in number: number[s] = 1 + sum(found[k] == kind for k in number)
        return f"<{kind}_{number[s]}>"
    q = pat.sub(sub, t["question"]); g = pat.sub(sub, t["truth"])
    return q, g, [dict(h, content=pat.sub(sub, h["content"])) for h in t["history"]], len(found)
REAL_VIEWS = ["full", "typed", "numbered"]
stats = collections.defaultdict(list)
for v in REAL_VIEWS:
    items = []
    for t in real:
        rid = "W-" + "".join(rnd.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))
        q, g, hist, n_ent = redact(t, v)
        labels["real"][rid] = dict(view=v, file=t["file"], subset=t["subset"], agent=t["agent"], step=int(t["step"]), n_entities=n_ent,
                                   n_steps=len(hist), agents=sorted({h["agent"] for h in hist}))
        stats[v].append(n_ent)
        items.append(dict(id=rid, question=q, ground_truth=g, agents=sorted({h["agent"] for h in hist}),
                          steps=[f"[step {h['i']}] {h['agent']}: {h['content']}" for h in hist], chars=sum(len(h["content"]) for h in hist)))
    rnd.shuffle(items)
    batches, cur, tot = [], [], 0
    for it in items:
        if cur and tot + it["chars"] > 110000: batches.append(cur); cur, tot = [], 0
        cur.append(it); tot += it["chars"]
    if cur: batches.append(cur)
    for b, items_b in enumerate(batches):
        d = f"{ROOT}/real/{v}/batch{b}"; os.makedirs(d, exist_ok=True)
        json.dump(dict(view=v, traces=items_b), open(f"{d}/input.json", "w"), indent=0)
    print(v, "batches:", len(batches), [len(b) for b in batches])
import statistics
print("entities detected per trace (numbered view): median", statistics.median(stats["numbered"]), "max", max(stats["numbered"]),
      "| traces with none:", sum(n == 0 for n in stats["numbered"]))
json.dump(labels, open(os.path.join(HERE, "labels.json"), "w"))
