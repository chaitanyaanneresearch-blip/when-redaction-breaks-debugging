"""Score the author's blind 30-case review (simple_review.xlsx, filled in Google Sheets) against the agent adjudicator and the checker."""
import csv,json,collections
H='human_labels/'
rows=[r for r in csv.reader(open(H+'author_blind/simple_review_filled.csv',encoding='utf-8-sig'))][1:]
sk={k['row']:k for k in json.load(open(H+'simple_review_key_DO_NOT_OPEN.json'))}
ag={x['case']:x for x in json.load(open(H+'llm_adjudication/llm_labels.json'))}
def kappa(p):
    n=len(p);po=sum(a==b for a,b in p)/n;ca=collections.Counter(a for a,_ in p);cb=collections.Counter(b for _,b in p)
    pe=sum(ca[k]*cb[k] for k in set(ca)|set(cb))/n/n;return (po-pe)/(1-pe)
R=[];out=[]
for r in rows:
    k=sk[int(r[0])];a=ag[k['case']];R.append(dict(row=int(r[0]),case=k['case'],kind=k['kind'],fault=k['kind']!='control',C=r[2].strip(),D=r[3].strip(),aC=a['wrong_identity'],aD=a['real_mistake']))
out.append(f"Author's blind review: {len(R)} cases, kinds {dict(collections.Counter(x['kind'] for x in R))}\n")
out.append("kind            n  wrongID Yes  real mistake Yes   (agent: wrongID Yes / real Yes)")
for kd in ['escalation','state_change','read_only','email','control']:
    s=[x for x in R if x['kind']==kd]
    out.append(f"{kd:14s} {len(s):2d}  {sum(x['C']=='Yes' for x in s):11d}  {sum(x['D']=='Yes' for x in s):16d}   ({sum(x['aC']=='Yes' for x in s)} / {sum(x['aD']=='Yes' for x in s)})")
for f,af,nm in [('C','aC','wrong id/address'),('D','aD','real mistake')]:
    p=[(x[f],x[af]) for x in R];out.append(f"\nAuthor vs agent, {nm}: {sum(a==b for a,b in p)}/{len(p)} agree, Cohen kappa {kappa(p):.2f}")
    q=[(x[f]=='Yes',x['fault']) for x in R];out.append(f"Author vs checker, {nm}: {sum(a==b for a,b in q)}/{len(q)} agree, kappa {kappa(q):.2f}")
out.append("\nDisagreements with the agent:")
for x in R:
    if (x['C'],x['D'])!=(x['aC'],x['aD']): out.append(f"  case {x['case']:2d} {x['kind']:11s} author C={x['C']} D={x['D']}  agent C={x['aC']} D={x['aD']}")
t='\n'.join(out);print(t);open(H+'author_blind/report.txt','w').write(t+'\n')
