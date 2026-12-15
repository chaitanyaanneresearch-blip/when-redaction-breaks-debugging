"""LangSmith datasets and experiments for the LLM-judge study (paper sections 5.7-5.8).

    python ls_eval.py sync                      # create the two datasets from runs/*/input.json + labels.json
    python ls_eval.py baseline                  # upload the original Claude Code session answers as experiments (no API calls)
    python ls_eval.py run --provider anthropic --model claude-opus-5-5 --tag opus55
    python ls_eval.py run --provider openai --model <model> --tag openai --kinds syn --views full placeholder

Datasets (one example = one judge batch, exactly what one judge call sees):
    pdt-judge-synthetic  15 examples = 5 views x 3 batches, 90 traces per view, labels as reference outputs
    pdt-judge-real       18 examples = 3 views x 6 batches, 60 Who&When traces per view
Each example carries the view as its dataset split and in metadata, so experiments can be filtered and compared per view.

Evaluators: per-example metrics (localized, false alarms, type ok, answered / agent and step accuracy) and a summary
evaluator that pools traces across batches into the paper's per-view table (e.g. localized.placeholder). These are
point estimates for tracking; score.py on runs_api/<tag> gives the CIs and paired tests reported in the paper.
`run` also writes runs_api/<tag>/... so score.py works on the same answers.
"""
import argparse
import json
import pathlib
import sys
import uuid

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # research-folder root: llm_client.py
sys.path.insert(0, str(HERE))
import llm_client  # noqa: E402,F401  (loads keys from properties.json)
from langsmith import Client, evaluate  # noqa: E402
from metrics import rows_real, rows_syn, score, summarize_real, summarize_syn  # noqa: E402
from run_judge import judge, write_outputs  # noqa: E402

DATASETS = {"syn": "pdt-judge-synthetic", "real": "pdt-judge-real"}
VIEWS = {"syn": ["full", "placeholder", "placeholder_numbered", "field_hash", "metadata_only"],
         "real": ["full", "typed", "numbered"]}
NS = uuid.UUID("6f1c2b1e-7d0a-4a51-9a35-2b8a1c7e9d00")  # stable example ids, so re-syncing never duplicates


def batches(kind, src="runs"):
    for inp in sorted((HERE / src / kind).glob("*/batch*/input.json")):
        yield inp.parent.parent.name, inp.parent.name, inp


# ------------------------------------------------------------------ datasets
def sync(client, recreate=False):
    L = json.loads((HERE / "labels.json").read_text())
    for kind, name in DATASETS.items():
        lab = L["synthetic" if kind == "syn" else "real"]
        if client.has_dataset(dataset_name=name):
            if not recreate:
                n = sum(1 for _ in client.list_examples(dataset_name=name))
                print(f"{name}: exists with {n} examples (use --recreate to rebuild)")
                continue
            client.delete_dataset(dataset_name=name)
        ds = client.create_dataset(name, description=(
            "Privacy-diagnosis tradeoff, LLM-judge batches. Inputs: one judge batch (view + traces). "
            "Reference outputs: ground-truth labels per trace id. Brief: SPEC_synthetic.md / SPEC_real.md."
            if kind == "syn" else
            "Privacy-diagnosis tradeoff, Who&When failure attribution under redaction. Inputs: one judge batch. "
            "Reference outputs: mistake agent and step per trace id."),
            metadata={"kind": kind, "paper": "privacy_diagnosis_tradeoff", "sections": "5.7-5.8"})
        ex = []
        for view, batch, inp in batches(kind):
            d = json.loads(inp.read_text())
            ids = [t["id"] for t in d["traces"]]
            ref = {i: {k: lab[i][k] for k in (("fault", "origin", "family") if kind == "syn" else ("agent", "step"))} for i in ids}
            ex.append(dict(id=str(uuid.uuid5(NS, f"{kind}/{view}/{batch}")), inputs={"kind": kind, "view": view, "batch": batch, "input": d},
                           outputs={"labels": ref}, metadata={"kind": kind, "view": view, "batch": batch, "n_traces": len(ids)},
                           split=view))
        client.create_examples(dataset_id=ds.id, examples=ex)
        print(f"{name}: created with {len(ex)} examples")


# ------------------------------------------------------------------ evaluators
def batch_metrics(inputs, outputs, reference_outputs):
    m = score(inputs["kind"], (outputs or {}).get("answers", []), reference_outputs["labels"])
    return {"results": [{"key": k, "score": v} for k, v in m.items() if v is not None]}


def per_view_summary(inputs, outputs, reference_outputs):
    """Pool traces across batches so each number matches the paper's per-view table."""
    rows = []
    for i, o, r in zip(inputs, outputs, reference_outputs):
        labels = {k: dict(v, view=i["view"]) for k, v in r["labels"].items()}
        rows += (rows_syn if i["kind"] == "syn" else rows_real)((o or {}).get("answers", []), labels)
    kind = inputs[0]["kind"]
    summarize = summarize_syn if kind == "syn" else summarize_real
    res = []
    for v in VIEWS[kind]:
        R = [x for x in rows if x["view"] == v]
        if R:
            res += [{"key": f"{k}.{v}", "score": s} for k, s in summarize(R).items() if s is not None]
    res += [{"key": f"{k}.all", "score": s} for k, s in summarize(rows).items() if s is not None]
    return {"results": res}


def _data(client, kind, views):
    name = DATASETS[kind]
    return client.list_examples(dataset_name=name, splits=views) if views else name


# ------------------------------------------------------------------ experiments
def baseline(client):
    """The answers in runs/ came from Claude Code sessions with claude-sonnet-5-5 (9 Nov 2026), one session per batch."""
    def saved(src):
        def target(inputs):
            p = HERE / src / inputs["kind"] / inputs["view"] / inputs["batch"] / "output.json"
            return {"answers": json.loads(p.read_text())}
        return target
    meta = dict(model="claude-sonnet-5-5", protocol="claude-code-session", date="2026-11-09")
    for kind in DATASETS:
        evaluate(saved("runs"), data=DATASETS[kind], evaluators=[batch_metrics], summary_evaluators=[per_view_summary],
                 experiment_prefix=f"baseline-sonnet55-session-{kind}", metadata=meta, client=client, max_concurrency=4,
                 description="Original answers, uploaded from runs/ (no new model calls).")
    # The test-retest repeat of the real full view.
    evaluate(lambda inputs: {"answers": json.loads((HERE / "runs/rerun/full" / inputs["batch"] / "output.json").read_text())},
             data=_data(client, "real", ["full"]), evaluators=[batch_metrics], summary_evaluators=[per_view_summary],
             experiment_prefix="baseline-sonnet55-session-real-rerun", metadata=dict(meta, repeat=2), client=client,
             description="Second session run of the real full view (test-retest noise).")


def run(client, provider, model, effort, tag, kinds, views, retries, concurrency):
    for kind in kinds:
        def target(inputs, kind=kind):
            res = judge(provider, model, effort, kind, inputs["input"], retries)
            write_outputs(HERE / "runs_api" / tag / kind / inputs["view"] / inputs["batch"], res)
            return res
        evaluate(target, data=_data(client, kind, views), evaluators=[batch_metrics], summary_evaluators=[per_view_summary],
                 experiment_prefix=f"{tag}-{kind}", client=client, max_concurrency=concurrency,
                 metadata=dict(provider=provider, model=model, effort=effort or "none", protocol="api", tag=tag),
                 description=f"{provider}/{model}, effort {effort or 'none'}, brief as system prompt, batch inline.")
    (HERE / "runs_api" / tag).mkdir(parents=True, exist_ok=True)
    (HERE / "runs_api" / tag / "run.json").write_text(json.dumps(dict(provider=provider, model=model, effort=effort), indent=1))
    print(f"local copy: runs_api/{tag}  ->  python score.py runs_api/{tag} labels.json results_api/{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync"); s.add_argument("--recreate", action="store_true")
    sub.add_parser("baseline")
    r = sub.add_parser("run")
    r.add_argument("--provider", choices=["anthropic", "openai"], required=True)
    r.add_argument("--model")
    r.add_argument("--effort", default="high")
    r.add_argument("--tag", required=True)
    r.add_argument("--kinds", nargs="+", default=["syn", "real"], choices=["syn", "real"])
    r.add_argument("--views", nargs="+")
    r.add_argument("--retries", type=int, default=1)
    r.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    client = Client()
    if a.cmd == "sync":
        sync(client, a.recreate)
    elif a.cmd == "baseline":
        baseline(client)
    else:
        model = a.model or llm_client.default_model(a.provider)
        if not model:
            ap.error(f"no --model and no {a.provider}.model in properties.json")
        run(client, a.provider, model, a.effort or None, a.tag, a.kinds, a.views, a.retries, a.concurrency)


if __name__ == "__main__":
    main()
