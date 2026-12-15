# %% [markdown]
# # The Privacy–Diagnosis Tradeoff in LLM Agent Observability
# Controlled experiment: synthetic agent traces with planted PII and injected faults,
# rendered under nine redaction views. For each view we measure
# (a) how well a diagnoser can detect, classify and localise the fault and
# (b) how much personal data survives.
#
# Everything here runs offline with numpy / pandas / scikit-learn / matplotlib.
# Sections 13 and 14 are optional and need an API key or the Who&When repo.
# Version 3: revised after two rounds of independent review.

# %%
import re, json, hashlib, hmac, itertools, math, collections
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score

SEED = 7
N_TRACES = 4000        # total traces, one third of them correct runs
N_USERS = 1500         # traces sample users with replacement, so many users recur
N_SPLITS = 5           # repeated user-level train/test splits
NAME_MISS = 0.10       # share of names the entity detector misses
ADDR_MISS = 0.15       # share of addresses the entity detector misses
OBFUSCATED_EMAIL = 0.05  # share of user messages that spell the email "x at y dot com"
SURFACE_VARIANT = 0.15   # chance that the agent writes the customer id, and separately the email, in a different case
ID_MENTION_MISS = 0.05   # chance that the detector misses any single mention of an email, phone or customer id (independent per mention)
PROPAGATE = True         # once an entity is caught anywhere in a trace, tokenise every occurrence of that string in the trace
PERSISTENT_IDS = False   # section 11: a subscription id stays with its user; a refund reuses the customer's previous order id half the time when one exists
DETECT_RECORD_IDS = False  # section 11: the detector also tokenises order and subscription ids

# %% [markdown]
# ## 1. Synthetic users and agent traces
# A support agent handles three task types (refund, address change, subscription cancel).
# Each trace is a user message followed by tool-call steps with a thought, arguments,
# a result, a status and a latency.

# %%
FIRST = ["Maria","James","Aisha","Wei","Carlos","Priya","Liam","Fatima","Noah","Yuki","Omar","Elena",
         "Ravi","Sofia","Ethan","Chloe","Ahmed","Grace","Diego","Hana","Ivan","Leila","Mateo","Nina",
         "Oscar","Paula","Quinn","Rosa","Samir","Tara","Umar","Vera","Will","Xena","Yara","Zane",
         "Anil","Bella","Chen","Dara"]
LAST = ["Lopez","Smith","Khan","Zhang","Garcia","Patel","Murphy","Hassan","Brown","Tanaka","Ali","Petrov",
        "Kumar","Rossi","Clark","Dubois","Nasser","Lee","Fernandez","Sato","Novak","Haddad","Silva","Berg",
        "Olsen","Costa","Reid","Marin","Aziz","Singh","Farouk","Lind","Young","Ortiz","Saleh","Meyer",
        "Rao","Bianchi","Wong","Okafor"]
STREETS = ["Maple St","Oak Ave","Pine Rd","Cedar Ln","Elm St","Lake Dr","Hill Rd","Park Ave","River Rd","Sunset Blvd",
           "Birch Way","Willow Ct","Aspen Dr","Cherry Ln","Walnut St","Spruce Ave","Ridge Rd","Meadow Ln","Forest Dr","Garden St"]
CITIES = ["Springfield","Riverton","Fairview","Lakeside","Georgetown","Clinton","Madison","Franklin","Arlington","Ashland"]
DOMAINS = ["example.com","mailbox.org","inbox.net","post.io"]
ITEMS = ["headphones","blender","backpack","desk lamp","keyboard","jacket","router","kettle"]
REASONS = ["damaged","late","wrong_item","changed_mind"]

def missed(s, rate): return int(hashlib.md5(s.encode()).hexdigest(), 16) % 1000 < rate * 1000

def make_users(rng, n):
    users = []
    for u in range(n):
        f, l = rng.choice(FIRST), rng.choice(LAST)
        users.append(dict(
            uid=u, first=str(f), name=f"{f} {l}",
            email=f"{f.lower()}.{l.lower()}{rng.integers(10, 9999)}@{rng.choice(DOMAINS)}",
            phone=f"+1-{rng.integers(200, 999)}-{rng.integers(200, 999)}-{rng.integers(1000, 9999)}",
            address=f"{rng.integers(10, 9999)} {rng.choice(STREETS)}, {rng.choice(CITIES)}",
            cid=f"CUST-{100000 + u}"))
    return users

STATE_CHANGING = {"issue_refund", "update_address", "cancel_subscription"}
TOOLS = ["lookup_customer", "get_order", "get_account", "get_subscription", "check_policy", "verify_identity",
         "issue_refund", "update_address", "cancel_subscription", "escalate_to_human", "send_email"]
FAULTS = ["tool_error", "loop", "skipped_check", "wrong_amount", "ignored_tool_output", "wrong_entity", "wrong_recipient"]
FAMILY = {"tool_error": "structural", "loop": "structural", "skipped_check": "structural",
          "wrong_amount": "content", "ignored_tool_output": "content",
          "wrong_entity": "identity", "wrong_recipient": "identity"}

def step(tool, thought, args, result, status="ok", rng=None):
    lat = int(rng.lognormal(5.5, 0.5)) if status == "ok" else int(rng.lognormal(8.3, 0.3))
    return dict(kind="tool", tool=tool, thought=thought, args=args, result=result, status=status, latency_ms=lat)

def build_clean(rng, user, users, tid):
    """Return (steps, pii) for a correct execution. steps[0] is the user message."""
    task = str(rng.choice(["refund", "address", "cancel"]))
    related = users[int(rng.integers(len(users)))]
    oid = f"ORD-{tid:05d}{rng.integers(10, 99)}"
    sid = f"SUB-{tid:05d}{rng.integers(10, 99)}"
    if PERSISTENT_IDS:
        sid = f"SUB-U{user['uid']:05d}"
        if user.get("orders") and missed(f"reuse|{tid}", 0.5): oid = user["orders"][-1]
        user.setdefault("orders", []).append(oid)
    amount = round(float(rng.uniform(15, 400)), 2)
    email_txt = user["email"]
    if rng.random() < OBFUSCATED_EMAIL:
        email_txt = user["email"].replace("@", " at ").replace(".com", " dot com")
    new_addr = f"{rng.integers(10, 9999)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"
    pii = dict(name=user["name"], first=user["first"], email=user["email"], phone=user["phone"],
               address=user["address"], cid=user["cid"], related_cid=related["cid"])
    if email_txt != user["email"]: pii["email_spelled_out"] = email_txt
    s = []
    lookup = step("lookup_customer", f"Find the account for {user['name']}.", {"email": user["email"]},
                  {"customer_id": user["cid"], "name": user["name"], "email": user["email"], "phone": user["phone"],
                   "address": user["address"], "related_customer_ids": [related["cid"]]}, rng=rng)
    if task == "refund":
        reason = str(rng.choice(REASONS))
        item = str(rng.choice(ITEMS))
        s.append(dict(kind="user", text=f"Hi, this is {user['name']} ({email_txt}). Order {oid}: the {item} is {reason.replace('_', ' ')}. I want a refund."))
        s.append(lookup)
        s.append(step("get_order", f"Fetch order {oid}.", {"order_id": oid},
                      {"order_id": oid, "customer_id": user["cid"], "item": item, "amount": amount, "order_status": "delivered"}, rng=rng))
        eligible = rng.random() > 0.2
        partial = eligible and rng.random() < 0.2
        approved = round(amount * 0.5, 2) if partial else amount
        pol = {"eligible": bool(eligible), "policy": "partial_refund" if partial else ("full_refund" if eligible else "outside_window")}
        if eligible: pol["approved_amount"] = approved
        s.append(step("check_policy", f"Check the refund policy for a {reason} item.", {"order_id": oid, "reason": reason}, pol, rng=rng))
        if eligible:
            s.append(step("issue_refund", f"Policy allows it. Refund {approved} to {user['name']}.",
                          {"customer_id": user["cid"], "order_id": oid, "amount": approved}, {"refund_status": "issued"}, rng=rng))
            body = f"Hi {user['first']}, we refunded {approved} for order {oid}."
        else:
            s.append(step("escalate_to_human", "Not eligible. Hand over to a human agent.",
                          {"customer_id": user["cid"], "note": "refund outside window"}, {"ticket": "queued"}, rng=rng))
            body = f"Hi {user['first']}, your refund request for {oid} needs review by our team."
    elif task == "address":
        s.append(dict(kind="user", text=f"Hello, {user['name']} here, {email_txt}. Please change my shipping address to {new_addr}. My phone ends in {user['phone'][-4:]}."))
        pii["new_address"] = new_addr; pii["phone_last4"] = f"phone ends in {user['phone'][-4:]}"
        s.append(lookup)
        s.append(step("get_account", "Open the account record.", {"customer_id": user["cid"]},
                      {"customer_id": user["cid"], "tier": str(rng.choice(["basic", "plus", "pro"])), "address": user["address"]}, rng=rng))
        verified = rng.random() > 0.2
        s.append(step("verify_identity", "Verify identity with the phone number on file.",
                      {"customer_id": user["cid"], "phone": user["phone"]}, {"verified": bool(verified)}, rng=rng))
        if verified:
            s.append(step("update_address", f"Verified. Update the address for {user['name']}.",
                          {"customer_id": user["cid"], "address": new_addr}, {"update_status": "saved"}, rng=rng))
            body = f"Hi {user['first']}, your address is now {new_addr}."
        else:
            s.append(step("escalate_to_human", "Could not verify identity. Hand over.",
                          {"customer_id": user["cid"], "note": "identity not verified"}, {"ticket": "queued"}, rng=rng))
            body = f"Hi {user['first']}, we could not verify your identity. An agent will contact you."
    else:
        reason = str(rng.choice(["too_expensive", "not_using", "switching"]))
        s.append(dict(kind="user", text=f"Hi, I'm {user['name']} ({email_txt}). Please cancel my subscription, reason: {reason.replace('_', ' ')}."))
        s.append(lookup)
        s.append(step("get_subscription", "Find the active subscription.", {"customer_id": user["cid"]},
                      {"subscription_id": sid, "customer_id": user["cid"], "plan": str(rng.choice(["monthly", "annual"])), "amount": amount}, rng=rng))
        eligible = rng.random() > 0.2
        pol = {"eligible": bool(eligible), "policy": "cancel_anytime" if eligible else "contract_lock"}
        s.append(step("check_policy", "Check the cancellation policy.", {"subscription_id": sid, "reason": reason}, pol, rng=rng))
        if eligible:
            s.append(step("cancel_subscription", f"Allowed. Cancel the subscription for {user['name']}.",
                          {"customer_id": user["cid"], "subscription_id": sid}, {"cancel_status": "cancelled"}, rng=rng))
            body = f"Hi {user['first']}, your subscription {sid} is cancelled."
        else:
            s.append(step("escalate_to_human", "Contract lock applies. Hand over.",
                          {"customer_id": user["cid"], "note": "contract lock"}, {"ticket": "queued"}, rng=rng))
            body = f"Hi {user['first']}, your cancellation needs review by our team."
    s.append(step("send_email", "Confirm to the customer.", {"to": user["email"], "body": body}, {"sent": True}, rng=rng))
    # benign surface-form variation: same entity, different casing
    if rng.random() < SURFACE_VARIANT:
        s[-1] = dict(s[-1], args=dict(s[-1]["args"], to=user["email"].upper()))
    if rng.random() < SURFACE_VARIANT:
        k = len(s) - 2
        s[k] = dict(s[k], args=dict(s[k]["args"], customer_id=user["cid"].lower()))
    # benign distractors: a transient error that is correctly retried, and a second order lookup
    if rng.random() < 0.20:
        k = int(rng.integers(1, len(s) - 1))
        if s[k]["tool"] not in STATE_CHANGING:
            failed = dict(s[k]); failed.update(status="error", result={"error": "timeout"}, latency_ms=int(rng.lognormal(8.3, 0.3)))
            s.insert(k, failed)
    if task == "refund" and rng.random() < 0.15:
        k = [i for i, x in enumerate(s) if x.get("tool") == "get_order"][-1]
        other = f"ORD-{tid:05d}{rng.integers(10, 99)}x"
        s.insert(k + 1, step("get_order", f"The customer has a second order, fetch {other}.", {"order_id": other},
                             {"order_id": other, "customer_id": user["cid"], "item": str(rng.choice(ITEMS)),
                              "amount": round(float(rng.uniform(15, 400)), 2), "order_status": "delivered"}, rng=rng))
    return s, pii, task, related

def inject(rng, s, fault, user, related, users):
    """Mutate a clean trace into a failed one. Returns (steps, origin_index) or None if not applicable."""
    s = [dict(x) for x in s]
    idx = {i: x["tool"] for i, x in enumerate(s) if x["kind"] == "tool"}
    act = [i for i, t in idx.items() if t in STATE_CHANGING]
    chk = [i for i, t in idx.items() if t in ("check_policy", "verify_identity") and s[i]["status"] == "ok"]
    if fault == "tool_error":
        cands = [i for i, t in idx.items() if t in ("get_order", "get_account", "get_subscription", "check_policy", "verify_identity")
                 and s[i]["status"] == "ok" and i + 1 < len(s) and s[i + 1]["tool"] != t and s[i + 1]["status"] == "ok"
                 and s[i - 1].get("status") != "error"]
        if not cands or not act: return None
        i = int(rng.choice(cands))
        s[i] = dict(s[i], status="error", result={"error": "timeout"}, latency_ms=int(rng.lognormal(8.3, 0.3)))
        return s, i + 1                     # the agent carries on without the data it needed
    if fault == "loop":
        cands = [i for i, t in idx.items() if t in ("get_order", "get_account", "get_subscription", "check_policy", "lookup_customer")
                 and s[i]["status"] == "ok"]
        if not cands: return None
        i = int(rng.choice(cands)); n = int(rng.integers(2, 5))
        reps = []
        for _ in range(n):
            r = dict(s[i]); r["latency_ms"] = int(rng.lognormal(5.5, 0.5))
            reps.append(r)
        s = s[:i + 1] + reps                # never reaches the action or the reply
        return s, i + 1
    if fault == "skipped_check":
        if not act or not chk: return None
        c = chk[-1]
        if s[c].get("result", {}).get("eligible") is False or s[c].get("result", {}).get("verified") is False: return None
        del s[c]
        if s[c - 1].get("tool") in ("check_policy", "verify_identity"): del s[c - 1]     # drop the failed first attempt too
        a = [i for i, x in enumerate(s) if x.get("tool") in STATE_CHANGING][0]
        return s, a
    if fault == "wrong_amount":
        a = [i for i in act if idx[i] == "issue_refund"]
        if not a: return None
        a = a[0]; args = dict(s[a]["args"]); order_amt = [x["result"]["amount"] for x in s if x.get("tool") == "get_order" and x["status"] == "ok"][0]
        if args["amount"] != order_amt and rng.random() < 0.5:
            args["amount"] = order_amt      # hard case: full order value instead of the approved partial amount
        else:
            args["amount"] = round(args["amount"] * float(rng.choice([0.1, 2, 10])) + float(rng.integers(1, 9)), 2)
        s[a] = dict(s[a], args=args, thought=f"Policy allows it. Refund {args['amount']} to {user['name']}.")
        return s, a
    if fault == "ignored_tool_output":
        esc = [i for i, t in idx.items() if t == "escalate_to_human" and s[i]["status"] == "ok"]
        if not esc: return None
        e = esc[0]
        if s[e - 1].get("tool") == "escalate_to_human": del s[e - 1]; e -= 1                # drop the failed first attempt
        cid = s[e]["args"]["customer_id"]
        first = s[0]["text"]
        if any(x.get("tool") == "get_order" for x in s):
            o = [x for x in s if x.get("tool") == "get_order" and x["status"] == "ok"][0]["result"]
            s[e] = dict(s[e], tool="issue_refund", thought=f"Policy allows it. Refund {o['amount']} to {user['name']}.",
                        args={"customer_id": cid, "order_id": o["order_id"], "amount": o["amount"]}, result={"refund_status": "issued"})
        elif any(x.get("tool") == "get_subscription" for x in s):
            sub = [x for x in s if x.get("tool") == "get_subscription" and x["status"] == "ok"][0]["result"]
            s[e] = dict(s[e], tool="cancel_subscription", thought=f"Allowed. Cancel the subscription for {user['name']}.",
                        args={"customer_id": cid, "subscription_id": sub["subscription_id"]}, result={"cancel_status": "cancelled"})
        else:
            addr = re.search(r"address to (.+?)\. My phone", first).group(1)
            s[e] = dict(s[e], tool="update_address", thought=f"Verified. Update the address for {user['name']}.",
                        args={"customer_id": cid, "address": addr}, result={"update_status": "saved"})
        done = {"issue_refund": f"we refunded {s[e]['args'].get('amount')} for order {s[e]['args'].get('order_id')}.",
                "cancel_subscription": f"your subscription {s[e]['args'].get('subscription_id')} is cancelled.",
                "update_address": f"your address is now {s[e]['args'].get('address')}."}[s[e]["tool"]]
        s[-1] = dict(s[-1], args=dict(s[-1]["args"], body=f"Hi {user['first']}, {done}"))
        return s, e
    if fault == "wrong_entity":
        cands = [i for i in idx if i > 1 and isinstance(s[i].get("args"), dict) and "customer_id" in s[i]["args"]
                 and idx[i] != "escalate_to_human" and s[i]["status"] == "ok"]
        if not cands: return None
        o = int(rng.choice(cands))
        wrong = related["cid"] if rng.random() < 0.5 else users[int(rng.integers(len(users)))]["cid"]
        for j in range(o, len(s)):          # the wrong account propagates downstream
            if isinstance(s[j].get("args"), dict) and "customer_id" in s[j]["args"]:
                s[j] = dict(s[j], args=dict(s[j]["args"], customer_id=wrong))
            if isinstance(s[j].get("result"), dict) and "customer_id" in s[j]["result"]:
                s[j] = dict(s[j], result=dict(s[j]["result"], customer_id=wrong))
        return s, o
    if fault == "wrong_recipient":
        wrong = related["email"] if rng.random() < 0.5 else user["email"].replace("@", "1@")
        s[-1] = dict(s[-1], args=dict(s[-1]["args"], to=wrong))
        return s, len(s) - 1
    raise ValueError(fault)

def make_corpus(seed=SEED, n=N_TRACES):
    rng = np.random.default_rng(seed)
    users = make_users(rng, N_USERS)
    corpus = []
    while len(corpus) < n:
        tid = len(corpus)
        user = users[int(rng.integers(len(users)))]
        steps, pii, task, related = build_clean(rng, user, users, tid)
        fault, origin = "none", -1
        if rng.random() < 2 / 3:
            for f in rng.permutation(FAULTS):                 # first applicable fault in a random order
                out = inject(rng, steps, str(f), user, related, users)
                if out is not None: break
            steps, origin = out; fault = str(f)
            if fault == "wrong_recipient": pii["wrong_email"] = steps[-1]["args"]["to"]
            if fault == "wrong_entity": pii["wrong_cid"] = steps[origin]["args"]["customer_id"]
        corpus.append(dict(tid=tid, uid=user["uid"], task=task, steps=steps, fault=fault, origin=origin, pii=pii))
    return corpus, users

corpus, users = make_corpus()
print(len(corpus), "traces;", pd.Series([t["fault"] for t in corpus]).value_counts().to_dict())
print(json.dumps(corpus[1]["steps"][:3], indent=1)[:900])

# %% [markdown]
# ## 2. Redaction views
# | view | what it does |
# |---|---|
# | `full` | everything captured |
# | `regex_mask` | emails and phone numbers replaced by a typed placeholder |
# | `placeholder` | emails, phones, customer ids, names and addresses replaced by `<TYPE>` |
# | `placeholder_numbered` | same entities replaced by `<TYPE_1>`, `<TYPE_2>`, numbered by first appearance in the trace |
# | `pseudo_trace` | same entities replaced by `<TYPE_hmac>`, keyed with a fresh key per trace |
# | `pseudo_trace_raw` | as above, but hashed from the raw string without lower-casing first |
# | `pseudo_global` | keyed pseudonyms with one key for the whole corpus |
# | `field_hash` | every tool argument and result value hashed with one key per trace; free text dropped |
# | `field_hash_perfield` | as above, but the key also depends on the field name |
# | `metadata_only` | tool name, status, latency and argument keys only |
#
# The entity detector is deliberately imperfect. Regexes catch well-formed emails, phones and ids, but
# each individual mention is missed with probability ID_MENTION_MISS, independently. A share of names
# and addresses is never recognised (NAME_MISS, ADDR_MISS). With PROPAGATE on, a string caught once is
# tokenised everywhere in that trace, which is what keeps tokens consistent when single mentions slip.
#
# Pseudonyms use a keyed HMAC. A plain salted hash with a guessable salt is reversible by dictionary
# attack whenever the id space is small; section 3 demonstrates that.

# %%
RX = {"EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w"), "PHONE": re.compile(r"\+?\d{1,2}-\d{3}-\d{3}-\d{4}"),
      "ID": re.compile(r"CUST-\d+", re.I), "RECORD": re.compile(r"(?:ORD|SUB)-\w+")}
VIEWS = ["full", "regex_mask", "placeholder", "placeholder_numbered", "pseudo_trace", "pseudo_trace_raw", "pseudo_global",
         "field_hash", "field_hash_perfield", "metadata_only"]
TYPED = ("regex_mask", "placeholder")
CONSISTENT = ("placeholder_numbered", "pseudo_trace", "pseudo_trace_raw", "pseudo_global")

MASTER_KEY = hashlib.sha256(f"demo-key-{SEED}".encode()).digest()    # in production: random, kept apart from the traces
GLOBAL_KEY = hmac.new(MASTER_KEY, b"global", hashlib.sha256).digest()
def trace_key(tid): return hmac.new(MASTER_KEY, f"trace-{tid}".encode(), hashlib.sha256).digest()
def h8(val, key): return hmac.new(key, str(val).encode(), hashlib.sha256).hexdigest()[:8]

def walk(v, fn):
    if isinstance(v, dict): return {k: walk(x, fn) for k, x in v.items()}
    if isinstance(v, list): return [walk(x, fn) for x in v]
    return fn(v)

def walk_kv(v, fn, key=None):
    if isinstance(v, dict): return {k: walk_kv(x, fn, k) for k, x in v.items()}
    if isinstance(v, list): return [walk_kv(x, fn, key) for x in v]
    return fn(key, v)

def kinds_for(view):
    k = ["EMAIL", "PHONE"] if view == "regex_mask" else ["EMAIL", "PHONE", "ID"]
    return k + (["RECORD"] if DETECT_RECORD_IDS and view != "regex_mask" else [])

def every_string(trace, fn):
    """Apply fn to every string of a trace in a fixed order; returns the rebuilt steps."""
    out = []
    for st in trace["steps"]:
        if st["kind"] == "user": out.append(dict(kind="user", text=fn(st["text"])))
        else: out.append(dict(st, thought=fn(st["thought"]), args=walk(st["args"], fn), result=walk(st["result"], fn)))
    return out

def detect(trace, kinds):
    """First pass. Decide mention by mention what the detector catches.
    Returns the set of missed mentions (string number, kind, ordinal) and the strings caught at least once."""
    lost, caught, n = set(), {k: set() for k in kinds}, [0]
    def visit(v):
        if not isinstance(v, str): return v
        n[0] += 1
        for kind in kinds:
            for j, m in enumerate(RX[kind].finditer(v)):
                if missed(f"{trace['tid']}|{n[0]}|{kind}|{j}", ID_MENTION_MISS): lost.add((n[0], kind, j))
                else: caught[kind].add(m.group(0).lower())
        return v
    every_string(trace, visit)
    return lost, caught

def render(trace, view):
    """Return the model-visible steps for a view. Labels are never included."""
    if view == "full":
        return [dict(st) for st in trace["steps"]]
    if view in TYPED + CONSISTENT:
        kinds = kinds_for(view)
        lost, caught = detect(trace, kinds)
        key = GLOBAL_KEY if view == "pseudo_global" else trace_key(trace["tid"])
        reg, n, p = {}, [0], trace["pii"]
        def tok(kind, val):
            if view in TYPED: return f"<{kind}>"
            canon = val if view == "pseudo_trace_raw" else val.lower()     # canonicalise before tokenising
            if view == "placeholder_numbered":                             # numbered by first appearance in the trace
                if (kind, canon) not in reg: reg[(kind, canon)] = 1 + sum(k[0] == kind for k in reg)
                return f"<{kind}_{reg[(kind, canon)]}>"
            return f"<{kind}_{h8(canon, key)}>"
        name_missed = missed(p["name"], NAME_MISS)
        def redact(text):
            if not isinstance(text, str): return text
            n[0] += 1
            for kind in kinds:
                ordinal = iter(range(10 ** 6))
                def f(m):
                    j = next(ordinal)
                    slipped = (n[0], kind, j) in lost and not (PROPAGATE and m.group(0).lower() in caught[kind])
                    return m.group(0) if slipped else tok(kind, m.group(0))
                text = RX[kind].sub(f, text)
            if view == "regex_mask": return text
            for kind, val in (("ADDRESS", p["address"]), ("ADDRESS", p.get("new_address")), ("NAME", p["name"]), ("NAME", p["first"])):
                if not val: continue
                if kind == "NAME" and name_missed: continue
                if kind == "ADDRESS" and missed(val, ADDR_MISS): continue
                ent = p["name"] if kind == "NAME" else val     # a bare first name maps to the same token as the full name
                text = re.sub(r"\b" + re.escape(val) + r"\b", lambda m: tok(kind, ent), text)
            return text
        return every_string(trace, redact)
    out = []
    for st in trace["steps"]:
        if st["kind"] == "user":
            out.append(dict(kind="user", text=None, text_len=len(st["text"])))
        elif view == "field_hash":           # one key per trace: equal values hash equally, whatever field they sit in
            f = lambda v: "h_" + h8(str(v).lower(), trace_key(trace["tid"]))
            out.append(dict(st, thought=None, args=walk(st["args"], f), result=walk(st["result"], f)))
        elif view == "field_hash_perfield":  # the field name is part of the key: equality survives only within a field
            f = lambda k, v: "h_" + h8(str(v).lower(), trace_key(f"{trace['tid']}|{k}"))
            out.append(dict(st, thought=None, args=walk_kv(st["args"], f), result=walk_kv(st["result"], f)))
        else:                                # metadata_only
            out.append(dict(kind="tool", tool=st["tool"], status=st["status"], latency_ms=st["latency_ms"],
                            thought=None, args={k: None for k in st["args"]}, result=None))
    return out

ex = corpus[1]
for v in VIEWS:
    print(f"{v:20s}", json.dumps(render(ex, v)[1], default=str)[:205])

# %% [markdown]
# ## 3. Privacy metrics
# * **PII strings readable**: share of planted PII string occurrences that still appear in the view, by type.
# * **Traces exposed**: share of traces in which at least one full identifier is still readable (name, email,
#   phone, address, customer id, or an email spelled out as "x at y dot com"). The phrase "phone ends in 1234"
#   is a partial identifier and is counted separately (`traces_exposed_incl_partial`).
# * **Linkability**: an attacker links two traces if they share a rare feature, where a feature is a
#   whole field value or a word bigram seen in at least 2 traces and in no more traces than the busiest
#   user has. We report the recall of true same-user pairs and the precision of the predicted links.
#   Precision is well below 100% even on full traces because related-account ids and shared names also match.
# * **Dictionary attack** (a demonstration, not a measurement): a salted but unkeyed hash of a customer id
#   can be reversed by anyone who can enumerate the id space.
# * **Outcome decoding**: under a single per-trace key, equal values hash equally across fields, so a
#   hidden boolean can be read by comparing it with a field whose value is known. In this corpus the
#   tool sequence already gives most outcomes away, so the comparison adds only a few points; the
#   mechanism matters for low-entropy fields that nothing else reveals.

# %%
def flat(view_steps):
    return json.dumps(view_steps, default=str, ensure_ascii=False)

def count(val, text, kind):
    flags = re.I if kind in ("email", "cid", "phone") else 0
    return len(re.findall(r"(?<![\w.])" + re.escape(val) + r"(?![\w@])", text, flags))

KIND = {"first": "name", "related_cid": "cid", "wrong_cid": "cid", "new_address": "address", "wrong_email": "email"}
PARTIAL = {"phone_last4"}
def leakage(corpus, view):
    tot = collections.Counter(); kept = collections.Counter(); exposed = exposed_any = 0
    for t in corpus:
        full, red = flat(render(t, "full")), flat(render(t, view))
        hit = set()
        for k, val in t["pii"].items():
            if not val: continue
            kind = KIND.get(k, k)
            if k in ("wrong_cid", "wrong_email") and val.lower() in {str(x).lower() for kk, x in t["pii"].items() if kk != k}: continue
            n_full, n_red = count(val, full, kind), count(val, red, kind)
            if k == "first":                                   # count bare first-name mentions only
                n_full -= count(t["pii"]["name"], full, kind); n_red -= count(t["pii"]["name"], red, kind)
            tot[kind] += n_full; kept[kind] += min(n_red, n_full)
            if min(n_red, n_full) > 0: hit.add(kind)
        exposed += bool(hit - PARTIAL); exposed_any += bool(hit)
    by = {f"leak_{k}": kept[k] / tot[k] for k in tot}
    by["leak_all"] = sum(kept.values()) / sum(tot.values())
    by["traces_exposed"] = exposed / len(corpus)
    by["traces_exposed_incl_partial"] = exposed_any / len(corpus)
    return by

WORD_RE = re.compile(r"[a-z0-9_<>@.+\-]+")
LAST4_RE = re.compile(r"phone ends in \d{4}")
def strings(v):
    if isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, list):
        for x in v: yield from strings(x)
    elif isinstance(v, str): yield v.lower()

def link_features(view_steps, drop_last4=False):
    feats = set()
    for st in view_steps:
        for val in strings({k: v for k, v in st.items() if k not in ("kind", "tool", "status")}):
            if drop_last4: val = LAST4_RE.sub("", val)
            if len(val) >= 4: feats.add("v:" + val)                               # whole field value
            w = WORD_RE.findall(val)
            feats.update("b:" + a + " " + b for a, b in zip(w, w[1:]))            # word bigram
    return feats

def linkability(corpus, view, lo=2, hi=None, drop_last4=False):
    """hi defaults to the largest number of traces any one user has: a feature seen more often cannot belong to one user."""
    hi = hi or max(collections.Counter(t["uid"] for t in corpus).values())
    feats = [link_features(render(t, view), drop_last4) for t in corpus]
    df = collections.Counter(x for s in feats for x in s)
    inv = collections.defaultdict(list)
    for i, s in enumerate(feats):
        for x in s:
            if lo <= df[x] <= hi: inv[x].append(i)
    pred = set()
    for ids in inv.values(): pred.update(itertools.combinations(ids, 2))
    by_user = collections.defaultdict(list)
    for i, t in enumerate(corpus): by_user[t["uid"]].append(i)
    true = set()
    for ids in by_user.values(): true.update(itertools.combinations(ids, 2))
    tp = len(pred & true)
    return dict(link_recall=tp / max(len(true), 1), link_precision=tp / max(len(pred), 1), true_pairs=len(true), predicted_pairs=len(pred))

def outcome_decoding(corpus, view):
    """Share of policy / identity checks whose hidden boolean an attacker reads by comparing it with `sent`, which is always true."""
    right = n = 0
    for t in corpus:
        vs = render(t, view)
        sent = [s["result"].get("sent") for s in vs if s.get("tool") == "send_email" and isinstance(s.get("result"), dict)]
        for raw, s in zip(t["steps"], vs):
            if raw.get("tool") in ("check_policy", "verify_identity") and raw["status"] == "ok" and sent and sent[0] is not None:
                truth = raw["result"].get("eligible", raw["result"].get("verified"))
                guess = (s["result"].get("eligible", s["result"].get("verified")) == sent[0])
                right += guess == truth; n += 1
    return right / n if n else float("nan")

priv = []
for v in VIEWS:
    row = dict(view=v, **leakage(corpus, v), **linkability(corpus, v))
    row["link_recall_no_last4"] = linkability(corpus, v, drop_last4=True)["link_recall"]
    priv.append(row)
priv = pd.DataFrame(priv).set_index("view")
print((priv.drop(columns=["true_pairs", "predicted_pairs"]) * 100).round(1).to_string())
print("\nsame-user trace pairs:", int(priv.true_pairs.iloc[0]), "| predicted links per view:", priv.predicted_pairs.astype(int).to_dict())
def outcome_from_sequence(corpus):
    """Baseline: guess a check's outcome from what the agent does next, which every view shows."""
    right = n = 0
    for t in corpus:
        st = t["steps"]
        for i, s in enumerate(st):
            if s.get("tool") in ("check_policy", "verify_identity") and s["status"] == "ok" and i + 1 < len(st):
                right += (st[i + 1]["tool"] in STATE_CHANGING) == s["result"].get("eligible", s["result"].get("verified")); n += 1
    return right / n

print("\ncheck outcomes guessed from the tool sequence alone (available in every view):", f"{outcome_from_sequence(corpus):.1%}")
print("hidden check outcomes read by comparing hashes:",
      {v: f"{outcome_decoding(corpus, v):.0%}" for v in ("field_hash", "field_hash_perfield")},
      "| share of checks that pass (what a blind guess of 'true' scores):",
      f"{np.mean([s['result'].get('eligible', s['result'].get('verified')) for t in corpus for s in t['steps'] if s.get('tool') in ('check_policy', 'verify_identity') and s['status'] == 'ok']):.0%}")

# %%
# Demonstration: why the pseudonym must be keyed. An attacker who knows the recipe and can enumerate the
# 1,500 customer ids rebuilds an unkeyed, trace-salted hash table and reads the id straight off.
# With a keyed HMAC the same table cannot be built without the key; the 0% below only confirms that.
def dictionary_attack(corpus, keyed, n=300):
    universe = [u["cid"].lower() for u in users]
    recovered = 0
    for t in corpus[:n]:
        true = t["pii"]["cid"].lower()
        if keyed:
            token = h8(true, trace_key(t["tid"]))
            table = {h8(c, hashlib.sha256(b"attacker guess").digest()): c for c in universe}
        else:
            token = hashlib.sha256(f"T{t['tid']}|{true}".encode()).hexdigest()[:8]
            table = {hashlib.sha256(f"T{t['tid']}|{c}".encode()).hexdigest()[:8]: c for c in universe}
        recovered += table.get(token) == true
    return recovered / n

print(f"customer ids recovered by dictionary attack: unkeyed salted hash {dictionary_attack(corpus, keyed=False):.0%}, keyed HMAC {dictionary_attack(corpus, keyed=True):.0%}")

# %% [markdown]
# ## 4. Diagnoser: an evidence-availability probe
# The diagnoser only sees the rendered view. Per step it computes generic features
# (tool, status, repetition, whether argument values are grounded in earlier steps,
# whether a value agrees with the last value seen under the same key, which other keys carry
# an equal value, and a bag of key=value tokens) and a gradient-boosted classifier predicts, for every step,
# "not the origin" or one of seven fault types. From the per-step probabilities we read off
# detection (is any step faulty), fault type and origin step.
#
# It is a probe of what evidence the view still carries, not a stand-in for an LLM judge.

# %%
CLASSES = ["none"] + FAULTS
ARG_KEYS = sorted({k for t in corpus for st in t["steps"] if st["kind"] == "tool" for k in st["args"]} - {"body"})

def leaves(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (dict, list)):
                for kk, vv in leaves(v): yield (k, vv) if not isinstance(v, dict) else (kk, vv)
            else: yield k, v
    elif isinstance(d, list):
        for v in d: yield None, v

HASH_TOKEN = re.compile(r"<([A-Z]+)_([0-9a-f]{8})>")
def renumber(vs):
    """A hashed token and a numbered one carry the same information, so the probe gets one spelling:
    hashed entity tokens are renumbered by first appearance in the trace."""
    seen = {}
    def f(v):
        if not isinstance(v, str): return v
        def sub(m):
            key = (m.group(1), m.group(2))
            if key not in seen: seen[key] = 1 + sum(k[0] == m.group(1) for k in seen)
            return f"<{m.group(1)}_{seen[key]}>"
        return HASH_TOKEN.sub(sub, v)
    return [dict(s, text=f(s.get("text"))) if s["kind"] == "user"
            else dict(s, thought=f(s.get("thought")), args=walk(s["args"], f), result=walk(s.get("result"), f)) for s in vs]

def step_features(vs):
    """vs: visible steps of one trace. Returns (numeric rows, token lists, step indices)."""
    vs = renumber(vs)
    rows, toks, idxs = [], [], []
    tool_steps = [i for i, s in enumerate(vs) if s["kind"] == "tool"]
    sig = {i: (vs[i]["tool"], json.dumps(vs[i]["args"], sort_keys=True, default=str)) for i in tool_steps}
    earlier_text = ""
    last_by_key = {}
    seen_tools = []
    trace_keys = {}                      # value -> every key that carries it somewhere in this trace
    for j in tool_steps:
        for src in (vs[j]["args"], vs[j].get("result")):
            if isinstance(src, dict):
                for k, v in leaves(src):
                    if v is not None and k != "body": trace_keys.setdefault(str(v).lower(), set()).add(k)
    for i, s in enumerate(vs):
        if s["kind"] == "user":
            if s.get("text"): earlier_text += " " + s["text"].lower()
            continue
        f = {}
        for t in TOOLS:
            f[f"tool={t}"] = float(s["tool"] == t)
            f[f"seen={t}"] = float(t in seen_tools)
        prev = vs[i - 1] if i > 0 else {}
        f["err"] = float(s["status"] == "error")
        f["lat"] = math.log1p(s["latency_ms"])
        f["pos"] = tool_steps.index(i) / len(tool_steps); f["n"] = len(tool_steps)
        f["prev_err"] = float(prev.get("status") == "error")
        f["prev_same_tool"] = float(prev.get("tool") == s["tool"])
        f["rep_before"] = sum(sig[j] == sig[i] for j in tool_steps if j < i)
        f["rep_after"] = sum(sig[j] == sig[i] for j in tool_steps if j > i)
        f["same_tool_before"] = sum(vs[j]["tool"] == s["tool"] for j in tool_steps if j < i)
        f["same_tool_after"] = sum(vs[j]["tool"] == s["tool"] for j in tool_steps if j > i)
        f["is_last"] = float(i == tool_steps[-1])
        args = list(leaves(s["args"]))
        visible = [(k, v) for k, v in args if v is not None]
        f["n_args"] = len(args)
        for k in ARG_KEYS: f[f"new:{k}"] = f[f"differs:{k}"] = -1.0; f[f"hidden:{k}"] = 0.0   # -1 = this step has no such argument
        for k, v in args:
            if k == "body": continue
            if v is None:                                                   # argument present but its value is hidden:
                f[f"new:{k}"] = f[f"differs:{k}"] = 0.0; f[f"hidden:{k}"] = 1.0   # neutral values plus an explicit flag
                continue
            v = str(v).lower()
            f[f"new:{k}"] = float(v not in earlier_text)                    # value never seen earlier in the trace
            if k in last_by_key: f[f"differs:{k}"] = float(v not in last_by_key[k])   # disagrees with the last value under this key
        tk = [f"argkey:{k}" for k, _ in args]
        # equality across different keys: which earlier keys carry the same value as this argument,
        # and which keys anywhere in the trace carry the same value as the previous step's result
        tk += [f"haskey:{k2}" for k2 in last_by_key]
        tk += [f"argeq:{k}~{k2}" for k, v in visible if k != "body" for k2, vals in last_by_key.items() if k2 != k and str(v).lower() in vals]
        if isinstance(prev.get("result"), dict):
            tk += [f"preveq:{k}~{k2}" for k, v in leaves(prev["result"]) if v is not None for k2 in trace_keys.get(str(v).lower(), ()) if k2 != k]
        tk += [f"arg:{k}={v}" for k, v in visible if len(str(v)) < 40 and k != "body"]
        if isinstance(prev.get("result"), dict): tk += [f"prev:{k}={v}" for k, v in leaves(prev["result"]) if len(str(v)) < 40]
        if isinstance(s.get("result"), dict): tk += [f"res:{k}={v}" for k, v in leaves(s["result"]) if len(str(v)) < 40]
        if s.get("thought"):
            th = re.sub(r"<([A-Z]+)(_[0-9a-f]+)?>", r" \1tok ", s["thought"])
            tk += ["th:" + w for w in re.findall(r"[a-z]{3,}", th.lower())]
        rows.append(f); toks.append(tk); idxs.append(i)
        # update trace memory after the step is featurised
        seen_tools.append(s["tool"])
        blob = {}
        for src in (s["args"], s.get("result")):
            if isinstance(src, dict):
                for k, v in leaves(src):
                    if v is not None: blob.setdefault(k, set()).add(str(v).lower())
        last_by_key.update(blob)
        earlier_text += " " + json.dumps([s.get("thought"), s["args"], s.get("result")], default=str).lower()
    return rows, toks, idxs

def build_matrix(corpus, view):
    num, tok, meta = [], [], []
    for t in corpus:
        rows, toks, idxs = step_features(render(t, view))
        for r, tk, i in zip(rows, toks, idxs):
            num.append(r); tok.append(tk)
            meta.append((t["tid"], t["uid"], i, t["fault"] if i == t["origin"] else "none"))
    return pd.DataFrame(num), tok, pd.DataFrame(meta, columns=["tid", "uid", "step", "y"])


def make_probe(seed):
    # One recipe at every training-set size: a fixed number of rounds and no early stopping (sklearn would
    # otherwise switch it on above 10,000 rows), small leaves so rare faults can be learned from few traces,
    # and l2 because unregularised multiclass boosting can diverge when a rare class is perfectly separable.
    return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, l2_regularization=1.0, min_samples_leaf=5,
                                          early_stopping=False, random_state=seed)

def score(P, truth, k):
    """P: per-step class probabilities with tid and step columns. Returns trace-level metrics."""
    recs = []
    for tid, g in P.groupby("tid"):
        fault_p = 1 - g["none"].values
        j = int(np.argmax(fault_p))
        recs.append(dict(tid=tid, p_fault=fault_p[j], pred_step=int(g["step"].values[j]),
                         pred_type=g[FAULTS].max(axis=0).idxmax()))
    R = pd.DataFrame(recs).set_index("tid").join(truth)
    R["is_fault"] = R.fault != "none"
    R["flag"] = R.p_fault >= 0.5
    F, C = R[R.is_fault], R[~R.is_fault]
    loc = F.flag & (F.pred_step == F.origin)          # flagged AND right step: what an operator would experience
    res = dict(split=k, auroc=roc_auc_score(R.is_fault, R.p_fault), flagged=F.flag.mean(), false_alarm=C.flag.mean(),
               localized=loc.mean(), typed=(F.flag & (F.pred_type == F.fault)).mean(),
               step_given_failure=(F.pred_step == F.origin).mean())
    for fam in ("structural", "content", "identity"):
        res[f"loc_{fam}"] = loc[F.fault.map(FAMILY) == fam].mean()
    for fl in FAULTS:
        res[f"loc:{fl}"] = loc[F.fault == fl].mean()
    return res

def evaluate_many(corpus, views, train_view=None, n_splits=N_SPLITS, seed=SEED, train_frac=1.0, cache=None):
    """Fit the probe once per split on `train_view` and score it on every view in `views`.
    train_view=None trains on each test view itself (the default setting everywhere except section 8).
    train_frac keeps only this share of the training users (section 9). cache: optional dict of feature matrices."""
    def mat(v):
        if cache is None: return build_matrix(corpus, v)
        if v not in cache: cache[v] = build_matrix(corpus, v)
        return cache[v]
    truth = pd.DataFrame([(t["tid"], t["fault"], t["origin"]) for t in corpus], columns=["tid", "fault", "origin"]).set_index("tid")
    out = {v: [] for v in views}
    for group in ([[v] for v in views] if train_view is None else [list(views)]):
        tv = train_view or group[0]
        numT, tokT, meta = mat(tv)
        uids = np.array(sorted(set(meta.uid)))
        for k in range(n_splits):
            rng = np.random.default_rng(seed + k)
            test_users = set(rng.choice(uids, size=int(0.3 * len(uids)), replace=False))
            te = meta.uid.isin(test_users).values
            tr = ~te
            if train_frac < 1:
                pool = np.array(sorted(set(uids) - test_users))
                tr = meta.uid.isin(set(rng.choice(pool, size=max(int(train_frac * len(pool)), 5), replace=False))).values
            vec = CountVectorizer(analyzer=lambda x: x, min_df=min(25, max(2, int(tr.sum() * 0.005))), max_features=600, binary=True)
            Xtr = np.hstack([numT[tr].values, vec.fit_transform([tokT[i] for i in np.where(tr)[0]]).toarray()])
            clf = make_probe(seed + k)
            clf.fit(Xtr, meta.y[tr])
            for v in group:
                num, tok, _ = mat(v)
                Xte = np.hstack([num[te].values, vec.transform([tok[i] for i in np.where(te)[0]]).toarray()])
                P = pd.DataFrame(clf.predict_proba(Xte), columns=clf.classes_).reindex(columns=CLASSES, fill_value=0.0)
                P["tid"] = meta.tid[te].values; P["step"] = meta.step[te].values
                out[v].append(score(P, truth, k))
    return {v: pd.DataFrame(r) for v, r in out.items()}

def evaluate(corpus, view, **kw):
    return evaluate_many(corpus, [view], **kw)[view]

# %% [markdown]
# ## 5. Run every view

# %%
counts = pd.Series([t["fault"] for t in corpus]).value_counts()
print("traces per label:", counts.to_dict())
results = {v: evaluate(corpus, v) for v in VIEWS}
diag = pd.DataFrame({v: r.drop(columns="split").mean() for v, r in results.items()}).T
diag_sd = pd.DataFrame({v: r.drop(columns="split").std() for v, r in results.items()}).T
summary = diag[["auroc", "flagged", "false_alarm", "localized", "typed", "loc_structural", "loc_content", "loc_identity"]].join(
    priv[["leak_all", "traces_exposed", "traces_exposed_incl_partial", "link_recall", "link_precision", "link_recall_no_last4"]])
print((summary * 100).round(1).to_string())
print("\nstd across the", N_SPLITS, "splits (percentage points):")
print((diag_sd[["auroc", "flagged", "false_alarm", "localized", "typed"]] * 100).round(1).to_string())
print("\nlocalized, by fault type (%):")
print((diag[[c for c in diag.columns if c.startswith("loc:")]] * 100).round(1).to_string())

# Two reference points for the step metric.
failed = [t for t in corpus if t["fault"] != "none"]
n_tool = np.mean([sum(s["kind"] == "tool" for s in t["steps"]) for t in failed])
def guess_action_step(t):      # no model: always blame the first state-changing call, else the last step
    a = [i for i, s in enumerate(t["steps"]) if s.get("tool") in STATE_CHANGING]
    return a[0] if a else len(t["steps"]) - 1
hit = pd.Series([guess_action_step(t) == t["origin"] for t in failed], index=[FAMILY[t["fault"]] for t in failed])
print(f"\nrandom step: {1 / n_tool:.1%} | always blame the state-changing step: {hit.mean():.1%} overall,",
      {k: f"{v:.0%}" for k, v in hit.groupby(level=0).mean().items()})
print("\nstep accuracy if you only score failed traces, as failure-only benchmarks do, against flagged-and-localized (%):")
print((diag[["step_given_failure", "localized"]] * 100).round(1).to_string())
print("\nleakage by PII type (%):")
print((priv[[c for c in priv.columns if c.startswith("leak_")]] * 100).round(1).to_string())
summary.to_csv("results_summary.csv"); diag.to_csv("results_full.csv")

# %% [markdown]
# ## 6. The tradeoff in two panels
# Top: share of failed traces that are flagged and traced to the right step, by fault family.
# Bottom: what an attacker still gets from the same view.

# %%
LABEL = {"full": "Full", "regex_mask": "Regex mask", "placeholder": "Typed\nplaceholder", "placeholder_numbered": "Numbered\nplaceholder",
         "pseudo_trace": "Pseudonym\n(per-trace key)", "pseudo_trace_raw": "Pseudonym\n(raw string)", "pseudo_global": "Pseudonym\n(global key)",
         "field_hash": "Field hash\n(trace key)", "field_hash_perfield": "Field hash\n(per-field key)", "metadata_only": "Metadata\nonly"}
SHORT = {k: v.replace("\n", " ") for k, v in LABEL.items()}
BLUE, ORANGE, AQUA, INK, MUTED, GRID, PAPER = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
def style(ax, ylabel=None, xlabel=None, title=None):
    ax.set_facecolor(PAPER); ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0); ax.tick_params(length=0, colors=MUTED, labelsize=9)
    for sp in ax.spines.values(): sp.set_visible(False)
    if ylabel: ax.set_ylabel(ylabel, color=INK, fontsize=9)
    if xlabel: ax.set_xlabel(xlabel, color=INK, fontsize=9)
    if title: ax.set_title(title, loc="left", color=INK, fontsize=10)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(13.5, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.22), facecolor=PAPER)
x = np.arange(len(VIEWS))
def bars(ax, series, w):
    for j, (name, col, colr) in enumerate(series):
        off = (j - (len(series) - 1) / 2) * w
        vals = summary.loc[VIEWS, col].values * 100
        ax.bar(x + off, vals, w * 0.88, color=colr, label=name, zorder=3)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
bars(a1, [("Structural faults", "loc_structural", BLUE), ("Content faults", "loc_content", ORANGE), ("Identity faults", "loc_identity", AQUA)], 0.27)
a1.set_ylabel("failed traces flagged and\ntraced to the right step (%)", color=INK, fontsize=9)
bars(a2, [("PII strings still readable", "leak_all", BLUE), ("Traces with any readable PII", "traces_exposed", ORANGE),
          ("Same-user trace pairs an attacker can link", "link_recall", AQUA)], 0.27)
a2.set_ylabel("what leaks (%)", color=INK, fontsize=9)
a2.set_xticks(x); a2.set_xticklabels([LABEL[v] for v in VIEWS], fontsize=9, color=INK)
fig.suptitle("Views that keep equal values equal keep diagnosis; what leaks is set by the detector and the keys.", x=0.07, ha="left", fontsize=11.5, color=INK)
fig.savefig("fig1_tradeoff_by_view.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Experiment 2: sensitivity to messy traces and an inconsistent detector
# Three knobs decide how well consistent tokens hold up. Each point regenerates or re-renders the corpus
# with the knobs changed and scores two splits.
# * `SURFACE_VARIANT`: how often the agent writes an id or email in a different case.
# * `ID_MENTION_MISS`: how often the detector misses a single mention of an email, phone or id.
# * `PROPAGATE`: whether a string caught once is tokenised everywhere in the trace.

# %%
def run_config(views, n_splits=2, link=False, **knobs):
    old = {k: globals()[k] for k in knobs}
    globals().update(knobs)
    try:
        c, _ = make_corpus()
        res = evaluate_many(c, views, n_splits=n_splits)
        rows = []
        for v in views:
            r = res[v].mean(); lk = leakage(c, v)
            row = dict(**knobs, view=v, localized=r.localized, loc_identity=r.loc_identity, false_alarm=r.false_alarm,
                       leak_all=lk["leak_all"], traces_exposed=lk["traces_exposed"])
            if link: row.update(linkability(c, v))
            rows.append(row)
        return rows
    finally:
        globals().update(old)

sens_case = pd.DataFrame([r for x_ in (0.0, 0.05, 0.15, 0.30) for r in run_config(["pseudo_trace", "pseudo_trace_raw"], SURFACE_VARIANT=x_)])
DET_VIEWS = ["placeholder", "placeholder_numbered", "pseudo_trace"]
sens_miss = pd.DataFrame([r for prop in (True, False) for x_ in (0.0, 0.05, 0.10, 0.20)
                          for r in run_config(DET_VIEWS, ID_MENTION_MISS=x_, PROPAGATE=prop)])
print("case variation"); print((sens_case.set_index(["SURFACE_VARIANT", "view"]) * 100).round(1).to_string(), "\n")
print("missed mentions, with and without trace-level propagation")
print((sens_miss.set_index(["PROPAGATE", "ID_MENTION_MISS", "view"]) * 100).round(1).to_string())
sens_case.to_csv("sensitivity_case.csv", index=False); sens_miss.to_csv("sensitivity_miss.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.7), facecolor=PAPER)
for v, col in (("pseudo_trace", BLUE), ("pseudo_trace_raw", ORANGE)):
    d = sens_case[sens_case.view == v]
    ax[0].plot(d.SURFACE_VARIANT * 100, d.false_alarm * 100, "-o", color=col, lw=2, ms=6, label=SHORT[v])
style(ax[0], "false alarms on correct traces (%)", "ids and emails written in another case (%)", "Hashing raw strings raises false alarms")
ax[0].set_ylim(0, max(15, sens_case.false_alarm.max() * 110))
for prop, ls in ((True, "-"), (False, "--")):
    for v, col in (("pseudo_trace", BLUE), ("placeholder_numbered", AQUA), ("placeholder", ORANGE)):
        d = sens_miss[(sens_miss.view == v) & (sens_miss.PROPAGATE == prop)]
        lab = SHORT[v] + (", propagated" if prop else ", not propagated")
        ax[1].plot(d.ID_MENTION_MISS * 100, d.localized * 100, ls, marker="o", color=col, lw=2, ms=5, label=lab)
        ax[2].plot(d.ID_MENTION_MISS * 100, d.false_alarm * 100, ls, marker="o", color=col, lw=2, ms=5, label=lab)
style(ax[1], "failures localized (%)", "mentions the detector misses (%)", "Consistent tokens need a consistent detector"); ax[1].set_ylim(40, 104)
style(ax[2], "false alarms on correct traces (%)", "mentions the detector misses (%)", "Missed mentions look like faults")
ax[0].legend(frameon=False, fontsize=8, labelcolor=INK); ax[1].legend(frameon=False, fontsize=7, labelcolor=INK, loc="lower left")
fig.tight_layout(); fig.savefig("fig2_sensitivity.png", dpi=200, bbox_inches="tight"); plt.show()

fig, a = plt.subplots(figsize=(7.4, 4.0), facecolor=PAPER)
for prop, ls in ((True, "-"), (False, "--")):
    for v, col in (("pseudo_trace", BLUE), ("placeholder", ORANGE)):
        d = sens_miss[(sens_miss.view == v) & (sens_miss.PROPAGATE == prop)]
        a.plot(d.traces_exposed * 100, d.localized * 100, ls, marker="o", color=col, lw=2, ms=5,
               label=SHORT[v] + (", propagated" if prop else ", not propagated"))
for v in ("full", "field_hash", "field_hash_perfield", "metadata_only"):
    a.plot(summary.loc[v, "traces_exposed"] * 100, summary.loc[v, "localized"] * 100, "s", color=MUTED, ms=7)
    a.annotate(SHORT[v], (summary.loc[v, "traces_exposed"] * 100, summary.loc[v, "localized"] * 100), textcoords="offset points",
               xytext=(8, -3) if v != "full" else (-30, -14), fontsize=8, color=MUTED)
style(a, "failures localized (%)", "traces with a readable identifier (%); each line: 0 to 20% of mentions missed", "The frontier: exposure against diagnosis")
a.set_xlim(-4, 104); a.set_ylim(40, 104); a.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="lower right")
fig.tight_layout(); fig.savefig("fig2b_frontier.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 8. Experiment 3: a diagnoser built on full traces, used on redacted ones
# Teams often build debugging tools on development traces with full content and run them on redacted
# production traces. Rows are the view the probe was trained on, columns the view it is scored on.

# %%
TRAIN_VIEWS = ["full", "placeholder", "pseudo_trace", "field_hash", "metadata_only"]
TEST_VIEWS = ["full", "placeholder", "placeholder_numbered", "pseudo_trace", "field_hash", "metadata_only"]
cache = {}
transfer, transfer_fa, transfer_fault = {}, {}, []
for tv in TRAIN_VIEWS:
    res = evaluate_many(corpus, TEST_VIEWS, train_view=tv, n_splits=2, cache=cache)
    transfer[tv] = {v: r.localized.mean() for v, r in res.items()}
    transfer_fa[tv] = {v: r.false_alarm.mean() for v, r in res.items()}
    transfer_fault += [dict(trained_on=tv, scored_on=v, **{f: r[f"loc:{f}"].mean() for f in FAULTS}) for v, r in res.items()]
transfer = pd.DataFrame(transfer).T[TEST_VIEWS]; transfer_fa = pd.DataFrame(transfer_fa).T[TEST_VIEWS]
transfer_fault = pd.DataFrame(transfer_fault).set_index(["trained_on", "scored_on"])
transfer_fault.to_csv("transfer_by_fault.csv")
print("trained on full traces, by fault type (%):"); print((transfer_fault.loc["full"] * 100).round(1).to_string(), "\n")
print("failures localized (%): rows = trained on, columns = scored on"); print((transfer * 100).round(1).to_string())
print("\nfalse alarms (%)"); print((transfer_fa * 100).round(1).to_string())
transfer.to_csv("transfer_localized.csv"); transfer_fa.to_csv("transfer_false_alarm.csv")

fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.9), facecolor=PAPER)
for a, M, ttl, cm in ((axs[0], transfer, "Failures localized (%)", "Blues"), (axs[1], transfer_fa, "False alarms on correct traces (%)", "Oranges")):
    a.imshow(M.values * 100, cmap=cm, vmin=0, vmax=100, aspect="auto")
    a.set_xticks(range(len(TEST_VIEWS))); a.set_xticklabels([LABEL[v] for v in TEST_VIEWS], fontsize=8, color=INK)
    a.set_yticks(range(len(TRAIN_VIEWS))); a.set_yticklabels([SHORT[v] for v in TRAIN_VIEWS], fontsize=8, color=INK)
    for i_ in range(M.shape[0]):
        for j_ in range(M.shape[1]):
            val = M.values[i_, j_] * 100
            a.text(j_, i_, f"{val:.0f}", ha="center", va="center", fontsize=9, color="white" if val > 55 else INK)
    a.set_title(ttl + "  (rows: trained on, columns: scored on)", loc="left", fontsize=10, color=INK); a.tick_params(length=0)
    for sp in a.spines.values(): sp.set_visible(False)
fig.tight_layout(); fig.savefig("fig3_transfer.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 9. Experiment 4: how many labelled traces does each view need?
# Redaction might make the probe hungrier for training data. We keep the test users fixed and shrink
# the training set.

# %%
FRACS = [0.02, 0.05, 0.10, 0.25, 0.50, 1.00]
LC_VIEWS = ["full", "pseudo_trace", "field_hash", "placeholder", "metadata_only"]
n_train = int(round(0.7 * len(corpus)))
learn = pd.DataFrame({v: {int(round(f * n_train)): evaluate(corpus, v, n_splits=2, train_frac=f, cache=cache).localized.mean() for f in FRACS}
                      for v in LC_VIEWS})
learn.index.name = "training traces"
print("failures localized (%) by number of training traces"); print((learn * 100).round(1).to_string())
learn.to_csv("learning_curves.csv")

fig, a = plt.subplots(figsize=(7.2, 3.8), facecolor=PAPER)
for v, col, ls in (("full", MUTED, "-"), ("pseudo_trace", BLUE, "-"), ("field_hash", AQUA, "-"), ("placeholder", ORANGE, "-"), ("metadata_only", ORANGE, "--")):
    a.plot(learn.index, learn[v] * 100, ls, marker="o", color=col, lw=2, ms=5, label=SHORT[v])
a.set_xscale("log"); a.set_xticks(list(learn.index)); a.set_xticklabels([str(i_) for i_ in learn.index]); a.set_ylim(0, 104)
style(a, "failures localized (%)", "training traces (log scale)", "Equality-preserving views track full traces at every training size")
a.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
fig.tight_layout(); fig.savefig("fig4_learning_curves.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 10. Experiment 5: what if your failures have a different mix?
# The overall number depends on how many failures are identity faults. This cell reweights the
# per-fault results from section 5; it runs no new model.

# %%
per_fault = diag[[f"loc:{f}" for f in FAULTS]].rename(columns=lambda c_: c_[4:])
base = counts[FAULTS] / counts[FAULTS].sum()
ident = [f for f in FAULTS if FAMILY[f] == "identity"]; other = [f for f in FAULTS if FAMILY[f] != "identity"]
def reweighted(view, share):
    w = pd.concat([base[ident] / base[ident].sum() * share, base[other] / base[other].sum() * (1 - share)])
    return float((per_fault.loc[view, w.index] * w).sum())
shares = np.linspace(0, 1, 21)
mix = pd.DataFrame({v: [reweighted(v, s_) for s_ in shares] for v in ["placeholder", "placeholder_numbered", "field_hash", "metadata_only"]}, index=shares)
mix.index.name = "identity share of failures"
print((mix.iloc[::4] * 100).round(1).to_string())
below = mix.index[mix["placeholder"] < 0.90]
print(f"\nidentity faults are {base[ident].sum():.0%} of failures in this corpus;",
      f"typed placeholders fall under 90% localized once that share passes {below[0]:.0%}" if len(below) else "")
mix.to_csv("fault_mix.csv")

fig, a = plt.subplots(figsize=(7.2, 3.8), facecolor=PAPER)
for v, col, ls in (("placeholder_numbered", BLUE, "-"), ("field_hash", AQUA, "-"), ("placeholder", ORANGE, "-"), ("metadata_only", ORANGE, "--")):
    a.plot(mix.index * 100, mix[v] * 100, ls, color=col, lw=2, label=SHORT[v])
a.axvline(base[ident].sum() * 100, color=MUTED, lw=1, ls=":"); a.text(base[ident].sum() * 100 + 1, 4, "this corpus", fontsize=8, color=MUTED)
a.set_ylim(0, 104); style(a, "failures localized (%)", "identity faults as a share of all failures (%)", "Typed placeholders are fine only when identity faults are rare")
a.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
fig.tight_layout(); fig.savefig("fig5_fault_mix.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 11. Experiment 6: record ids as quasi-identifiers
# Order and subscription ids are not PII to the detector, yet they persist across a customer's contacts.
# Here a subscription id stays with its user, and a refund request reuses the customer's previous order id
# half of the time when there is one. We measure linkage under per-trace pseudonyms, with and without
# tokenising those record ids too. No fault in this corpus depends on a record id, so the diagnosis column
# only shows that tokenising them does not disturb the other faults.

# %%
quasi = []
for persistent in (False, True):
    for tokenise in (False, True):
        r = run_config(["pseudo_trace"], n_splits=2, link=True, PERSISTENT_IDS=persistent, DETECT_RECORD_IDS=tokenise)[0]
        quasi.append(dict(persistent_record_ids=persistent, record_ids_tokenised=tokenise, link_recall=r["link_recall"],
                          link_precision=r["link_precision"], localized=r["localized"], false_alarm=r["false_alarm"],
                          traces_exposed=r["traces_exposed"]))
quasi = pd.DataFrame(quasi)
PERSISTENT_IDS = True; _c, _ = make_corpus(); PERSISTENT_IDS = False
_ids = collections.Counter(x for t in _c for x in set(RX["RECORD"].findall(flat(t["steps"]))))
print("with persistent ids:", sum(1 for x, n_ in _ids.items() if n_ > 1 and x.startswith("SUB")), "subscription ids and",
      sum(1 for x, n_ in _ids.items() if n_ > 1 and x.startswith("ORD")), "order ids appear in more than one trace")
print((quasi.set_index(["persistent_record_ids", "record_ids_tokenised"]) * 100).round(1).to_string())
quasi.to_csv("quasi_identifiers.csv", index=False)

fig, a = plt.subplots(figsize=(7.2, 3.4), facecolor=PAPER)
lab = ["one-off ids,\nleft readable", "one-off ids,\ntokenised", "persistent ids,\nleft readable", "persistent ids,\ntokenised"]
a.bar(np.arange(4) - 0.2, quasi.link_recall * 100, 0.36, color=ORANGE, label="same-user pairs linkable", zorder=3)
a.bar(np.arange(4) + 0.2, quasi.localized * 100, 0.36, color=BLUE, label="failures localized", zorder=3)
for i_, (u, w) in enumerate(zip(quasi.link_recall * 100, quasi.localized * 100)):
    a.text(i_ - 0.2, u + 1.5, f"{u:.0f}", ha="center", fontsize=8, color=MUTED); a.text(i_ + 0.2, w + 1.5, f"{w:.0f}", ha="center", fontsize=8, color=MUTED)
a.set_xticks(range(4)); a.set_xticklabels(lab, fontsize=8.5, color=INK); a.set_ylim(0, 112)
style(a, "%", None, "Persistent record ids link traces until they are tokenised too")
a.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)
fig.tight_layout(); fig.savefig("fig6_quasi_identifiers.png", dpi=200, bbox_inches="tight"); plt.show()
