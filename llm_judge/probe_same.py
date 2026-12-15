"""Run the feature probe on the same 90 traces the LLM judge saw.
The probe is trained in each view on every trace whose user does not appear in the 90-trace sample."""
import io, contextlib, json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
import matplotlib; matplotlib.use("Agg")
src = open(os.path.join(HERE, "..", "sim.py")).read()
head = src[:src.index("# %% [markdown]\n# ## 5. Run every view")]
with contextlib.redirect_stdout(io.StringIO()): exec(head)

L = json.load(open(os.path.join(HERE, "labels.json")))["synthetic"]
tids = sorted({l["tid"] for l in L.values()})
by_tid = {t["tid"]: t for t in corpus}
test_users = {by_tid[t]["uid"] for t in tids}
VIEWS5 = ["full", "placeholder", "placeholder_numbered", "field_hash", "metadata_only"]
out = []
for v in VIEWS5:
    num, tok, meta = build_matrix(corpus, v)
    te = meta.tid.isin(tids).values
    tr = ~meta.uid.isin(test_users).values
    vec = CountVectorizer(analyzer=lambda x: x, min_df=min(25, max(2, int(tr.sum() * 0.005))), max_features=600, binary=True)
    Xtr = np.hstack([num[tr].values, vec.fit_transform([tok[i] for i in np.where(tr)[0]]).toarray()])
    clf = make_probe(SEED); clf.fit(Xtr, meta.y[tr])
    Xte = np.hstack([num[te].values, vec.transform([tok[i] for i in np.where(te)[0]]).toarray()])
    P = pd.DataFrame(clf.predict_proba(Xte), columns=clf.classes_).reindex(columns=CLASSES, fill_value=0.0)
    P["tid"] = meta.tid[te].values; P["step"] = meta.step[te].values
    for tid, g in P.groupby("tid"):
        fp = 1 - g["none"].values; j = int(np.argmax(fp)); t = by_tid[tid]
        out.append(dict(view=v, tid=int(tid), fault=t["fault"], origin=int(t["origin"]), flagged=bool(fp[j] >= 0.5),
                        pred_step=int(g["step"].values[j]), pred_type=str(g[FAULTS].max(axis=0).idxmax())))
    print(v, "train traces", int(meta.tid[tr].nunique()), "test traces", int(meta.tid[te].nunique()), flush=True)
json.dump(out, open(sys.argv[1], "w"))
print("done")
