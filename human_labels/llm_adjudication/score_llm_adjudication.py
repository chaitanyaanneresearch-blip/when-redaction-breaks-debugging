"""Score the blind LLM adjudication (stand-in for the human adjudication of round-8 must-fix 3) against the checker labels."""
import json,collections,sys
H='human_labels/'
lab=json.load(open(H+'llm_adjudication/llm_labels.json'))
key={k['case']:k for k in json.load(open(H+'answer_key_DO_NOT_OPEN.json'))}
assert sorted(l['case'] for l in lab)==sorted(key)
rows=[];out=[]
for l in sorted(lab,key=lambda x:x['case']):
    k=key[l['case']];kind=k['kind'] or 'control';fault=k['checker_fault']!='none'
    rows.append((kind,fault,l['wrong_identity'],l['real_mistake'],l['first_wrong_step'],k['checker_origin'],l))
def tab(field):
    t=collections.defaultdict(collections.Counter)
    for r in rows: t[r[0]][r[field]]+=1
    return t
out.append(f"Blind LLM adjudication of {len(rows)} held-out natural-study cases (full traces)\n")
for name,f in [('wrong_identity (G)',2),('real_mistake (J)',3)]:
    out.append(f"== {name} by checker kind ==")
    for kind,c in sorted(tab(f).items()):
        n=sum(c.values());out.append(f"  {kind:14s} n={n:2d}  "+'  '.join(f"{v}={c[v]}" for v in ('Yes','No','Unsure')))
    out.append('')
# agreement with checker
for name,f in [('wrong_identity',2),('real_mistake',3)]:
    agree=sum(1 for r in rows if r[f]!='Unsure' and (r[f]=='Yes')==r[1]);dec=sum(1 for r in rows if r[f]!='Unsure')
    out.append(f"Agreement with checker on {name}: {agree}/{dec} decided cases ({100*agree/dec:.1f}%); Unsure={len(rows)-dec}")
    tp=sum(1 for r in rows if r[1] and r[f]=='Yes');nf=sum(1 for r in rows if r[1]);fp=sum(1 for r in rows if not r[1] and r[f]=='Yes');nc=len(rows)-nf
    out.append(f"  checker faults confirmed Yes: {tp}/{nf};  controls called Yes: {fp}/{nc}")
st=[r for r in rows if r[1] and r[2]=='Yes' and r[4] is not None and r[5] is not None]
out.append(f"\nFirst wrong step equals checker origin: {sum(1 for r in st if int(r[4])==int(r[5]))}/{len(st)} (faults both call wrong)")
out.append("\n== Disagreements (checker vs adjudicator real_mistake) ==")
for r in rows:
    if r[3]=='Unsure' or (r[3]=='Yes')!=r[1]:
        out.append(f"  case {r[6]['case']:2d} kind={r[0]:12s} checker={'fault' if r[1] else 'none'} G={r[2]} J={r[3]}: {r[6]['notes']}")
txt='\n'.join(out);print(txt);open(H+'llm_adjudication/report.txt','w').write(txt+'\n')
