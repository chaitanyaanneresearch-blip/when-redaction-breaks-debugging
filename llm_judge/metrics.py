"""Scoring rules for the LLM-judge experiment, shared by LangSmith evaluators and run feedback.

The definitions are the same as score.py (which stays the source of the paper's numbers, CIs and paired tests):
- synthetic: a missing answer counts as "not flagged"; localized = flagged and faulty and origin_step == origin;
  type ok = flagged and faulty and fault_type == fault; false alarm = flagged on a correct trace.
- real: a missing answer is left out (as score.py does); agent = exact name; step = exact int; near = within 1.
All rates are fractions in [0, 1]; None when the denominator is empty.
"""
FAMILIES = ["structural", "content", "identity"]


def _rate(k, n):
    return k / n if n else None


def rows_syn(answers, labels):
    by_id = {a.get("id"): a for a in answers if isinstance(a, dict)}
    rows = []
    for rid, lb in labels.items():
        a = by_id.get(rid, {})
        faulty, flagged = lb["fault"] != "none", bool(a.get("fault_present"))
        rows.append(dict(view=lb.get("view"), family=lb["family"], fault=lb["fault"], faulty=faulty, flagged=flagged,
                         answered=rid in by_id,
                         loc=flagged and faulty and a.get("origin_step") == lb["origin"],
                         typ=flagged and faulty and a.get("fault_type") == lb["fault"]))
    return rows


def rows_real(answers, labels):
    by_id = {a.get("id"): a for a in answers if isinstance(a, dict)}
    rows = []
    for rid, lb in labels.items():
        a = by_id.get(rid)
        if a is None:
            rows.append(dict(view=lb.get("view"), answered=False))
            continue
        try:
            st = int(a.get("step"))
        except (TypeError, ValueError):
            st = None
        rows.append(dict(view=lb.get("view"), answered=True, agent=str(a.get("agent")) == lb["agent"],
                         step=st == int(lb["step"]), near=st is not None and abs(st - int(lb["step"])) <= 1))
    return rows


def summarize_syn(rows):
    F = [r for r in rows if r["faulty"]]
    C = [r for r in rows if not r["faulty"]]
    out = dict(localized=_rate(sum(r["loc"] for r in F), len(F)),
               type_ok=_rate(sum(r["typ"] for r in F), len(F)),
               flagged=_rate(sum(r["flagged"] for r in F), len(F)),
               false_alarm_rate=_rate(sum(r["flagged"] for r in C), len(C)),
               answered=_rate(sum(r["answered"] for r in rows), len(rows)))
    for fam in FAMILIES:
        Ff = [r for r in F if r["family"] == fam]
        out[f"localized_{fam}"] = _rate(sum(r["loc"] for r in Ff), len(Ff))
    return out


def summarize_real(rows):
    A = [r for r in rows if r["answered"]]
    return dict(agent_acc=_rate(sum(r["agent"] for r in A), len(A)),
                step_acc=_rate(sum(r["step"] for r in A), len(A)),
                step_within_1=_rate(sum(r["near"] for r in A), len(A)),
                answered=_rate(len(A), len(rows)))


def score(kind, answers, labels):
    """Per-batch metrics for one judge reply. kind is 'syn' or 'real'; labels maps trace id -> label."""
    if kind == "syn":
        return summarize_syn(rows_syn(answers, labels))
    return summarize_real(rows_real(answers, labels))
