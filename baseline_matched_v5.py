"""Round-8 must-fix 4: recompute the tool-sequence baseline on the same checks outcome_decoding scores
(ok checks in traces whose field-hash view shows a send_email result). Runs sim.py up to line 535; no model calls."""
import io,contextlib
src=open('sim.py').read().splitlines()
ns={'__name__':'sim_partial'}
with contextlib.redirect_stdout(io.StringIO()): exec(compile('\n'.join(src[:535]),'sim.py','exec'),ns)
corpus,render,SC=ns['corpus'],ns['render'],ns['STATE_CHANGING']
def both(view):
    seq_r=dec_r=n=0;all_r=all_n=0
    for t in corpus:
        st=t['steps'];vs=render(t,view)
        sent=[s['result'].get('sent') for s in vs if s.get('tool')=='send_email' and isinstance(s.get('result'),dict)]
        for i,(raw,s) in enumerate(zip(st,vs)):
            if raw.get('tool') in ('check_policy','verify_identity') and raw['status']=='ok':
                truth=raw['result'].get('eligible',raw['result'].get('verified'))
                if i+1<len(st): all_n+=1; all_r+=(st[i+1]['tool'] in SC)==truth
                if sent and sent[0] is not None:
                    n+=1;dec_r+=(s['result'].get('eligible',s['result'].get('verified'))==sent[0])==truth
                    seq_r+=(i+1<len(st) and st[i+1]['tool'] in SC)==truth
    return all_r/all_n,all_n,seq_r/n,dec_r/n,n
for v in ('field_hash','field_hash_perfield'):
    a,an,s,d,n=both(v);print(f"{v}: sequence baseline all ok checks {a:.1%} (n={an}); on the decoded checks: sequence {s:.1%}, hash comparison {d:.1%} (n={n})")
