# %% [markdown]
# ## 12. What this does and does not show
# * The probe is a ceiling on what evidence a view still carries. It reaches 99% on full traces, where
#   published LLM judges reach 14% on real ones, so absolute levels do not transfer.
# * Fault families were built with known evidence needs. The family pattern is by design; the notebook
#   measures how a given view, detector and attacker interact with it.
# * Placeholders and pseudonyms share one detector, so their verbatim leakage is equal by construction.
#   The numbers that are not built in are the diagnostic gap, the linkage through missed entities and
#   the sensitivity curves in section 7.
# * "Metadata only" removes every planted string. Timing, tool sequence and message length remain and
#   were not attacked.
#
# ## 13. Optional: replace the probe with an LLM judge
# The probe above measures whether the evidence is still in the view. To measure what an LLM
# debugger actually does with each view, set `RUN_LLM = True` and provide an API key.
# This cell was **not** run for the numbers in the write-up.

# %%
RUN_LLM = False
LLM_PROVIDER = "anthropic"            # or "openai"
LLM_MODEL = "claude-sonnet-5-5"       # any chat model you have access to
N_LLM = 80                            # traces per view

def judge_prompt(visible_steps):
    lines = [f"[{i}] " + json.dumps(s, default=str) for i, s in enumerate(visible_steps)]
    return ("You are debugging a customer-support agent. Below is one execution trace; some fields may be redacted.\n"
            "Decide whether the agent made a mistake. If it did, name the fault type and the index of the first step "
            "where the agent went wrong.\n"
            f"Fault types: {', '.join(FAULTS)}.\n"
            'Answer with JSON only: {"fault_present": true|false, "fault_type": "<type or null>", "origin_step": <int or null>}\n\n'
            + "\n".join(lines))

def parse_judge(text):
    m = re.search(r"\{.*\}", text, re.S)
    try: d = json.loads(m.group(0))
    except Exception: return dict(fault_present=False, fault_type=None, origin_step=None, invalid=True)
    return dict(fault_present=bool(d.get("fault_present")), fault_type=d.get("fault_type"), origin_step=d.get("origin_step"), invalid=False)

def call_llm(prompt):
    # Keys and LangSmith tracing come from properties.json via llm_client.py in the project folder.
    # max_tokens is left large: current models think before answering, and a 200-token cap truncated replies.
    import sys, pathlib
    for d in (pathlib.Path.cwd(), *pathlib.Path.cwd().parents):
        if (d / "llm_client.py").exists():
            sys.path.insert(0, str(d)); break
    from llm_client import complete
    return complete(LLM_PROVIDER, LLM_MODEL, system=None, user=prompt, max_tokens=16000)[0]

def llm_evaluate(corpus, view, n=N_LLM, seed=SEED, call=None):
    call = call or call_llm
    rng = np.random.default_rng(seed)
    rows = []
    for i in rng.choice(len(corpus), size=n, replace=False):      # same sample for every view
        t = corpus[int(i)]
        p = parse_judge(call(judge_prompt(render(t, view))))
        failed = t["fault"] != "none"
        rows.append(dict(failed=failed, flag=p["fault_present"], invalid=p["invalid"],
                         localized=failed and p["fault_present"] and p["origin_step"] == t["origin"],
                         typed=failed and p["fault_present"] and p["fault_type"] == t["fault"], family=FAMILY.get(t["fault"])))
    R = pd.DataFrame(rows); F = R[R.failed]
    out = dict(view=view, n=len(R), flagged=F.flag.mean(), false_alarm=R[~R.failed].flag.mean(), localized=F.localized.mean(),
               typed=F.typed.mean(), invalid=R.invalid.mean())
    out.update({f"loc_{k}": g.localized.mean() for k, g in F.groupby("family")})
    return out

if RUN_LLM:
    llm = pd.DataFrame([llm_evaluate(corpus, v) for v in VIEWS]).set_index("view")
    print((llm.drop(columns="n") * 100).round(1).to_string())
else:
    print("Skipped. Set RUN_LLM = True to run", N_LLM, "traces x", len(VIEWS), "views =", N_LLM * len(VIEWS), "calls.")

# %% [markdown]
# ## 14. Optional: real failure traces (Who&When)
# `git clone https://github.com/mingyin1/Agents_Failure_Attribution` next to this notebook.
# The cell loads the 184 annotated failures, applies redaction views that need no planted entities,
# and (with `RUN_LLM = True`) scores an all-at-once judge on agent and step attribution.

# %%
import os, glob
WHOWHEN_DIR = "Agents_Failure_Attribution/Who&When"
URL_RE = re.compile(r"https?://\S+")
GEN_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w")
GEN_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")
WW_VIEWS = ["full", "pseudo_trace", "truncate_200", "metadata_only"]

def load_whowhen(root=WHOWHEN_DIR):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        hist = [dict(i=i, agent=h.get("name") or h.get("role") or "", content=str(h.get("content", ""))) for i, h in enumerate(d["history"])]
        rows.append(dict(id=os.path.basename(f), subset=os.path.basename(os.path.dirname(f)), question=d.get("question", ""),
                         history=hist, mistake_agent=d.get("mistake_agent"), mistake_step=str(d.get("mistake_step"))))
    return rows

def ww_render(t, view):
    key = trace_key(t["id"])
    def red(c):
        if view == "full": return c
        if view == "metadata_only": return f"<{len(c)} chars>"
        if view == "truncate_200": return c[:200] + (f" <+{len(c) - 200} chars>" if len(c) > 200 else "")
        for kind, rx in (("EMAIL", GEN_EMAIL), ("PHONE", GEN_PHONE), ("URL", URL_RE)):
            c = rx.sub(lambda m: f"<{kind}_{h8(m.group(0).lower(), key)}>", c)
        return c
    return [dict(h, content=red(h["content"])) for h in t["history"]]

def ww_prompt(t, view):
    body = "\n".join(f"[step {h['i']}] {h['agent']}: {h['content']}" for h in ww_render(t, view))
    agents = sorted({h["agent"] for h in t["history"]})
    q = t["question"] if view == "full" else "<hidden>" if view == "metadata_only" else t["question"]
    return (f"A multi-agent system failed this task: {q}\nAgents: {agents}\nSome content may be redacted.\n"
            'Name the agent and the step most responsible for the failure. JSON only: {"agent": "<name>", "step": <int>}\n\n' + body)

if os.path.isdir(WHOWHEN_DIR):
    ww = load_whowhen()
    txt = [" ".join(h["content"] for h in t["history"]) for t in ww]
    print(len(ww), "traces;", "median steps", int(np.median([len(t["history"]) for t in ww])), "; median chars", int(np.median([len(x) for x in txt])))
    print("traces with an email-like match:", sum(bool(GEN_EMAIL.search(x)) for x in txt), "| phone-like:", sum(bool(GEN_PHONE.search(x)) for x in txt),
          "| URL:", sum(bool(URL_RE.search(x)) for x in txt))
    for v in WW_VIEWS:
        kept = np.mean([sum(len(h["content"]) for h in ww_render(t, v)) / max(sum(len(h["content"]) for h in t["history"]), 1) for t in ww])
        print(f"  {v:14s} characters kept: {kept:6.1%}")
    if RUN_LLM:
        res = []
        for v in WW_VIEWS:
            hit_a = hit_s = 0
            for t in ww:
                m = re.search(r"\{.*\}", call_llm(ww_prompt(t, v)), re.S)
                try: d = json.loads(m.group(0))
                except Exception: d = {}
                hit_a += str(d.get("agent")) == str(t["mistake_agent"]); hit_s += str(d.get("step")) == t["mistake_step"]
            res.append(dict(view=v, agent_acc=hit_a / len(ww), step_acc=hit_s / len(ww)))
        print(pd.DataFrame(res).set_index("view").mul(100).round(1).to_string())
else:
    print("Who&When not found at", WHOWHEN_DIR, "- clone the repo to run this section.")
