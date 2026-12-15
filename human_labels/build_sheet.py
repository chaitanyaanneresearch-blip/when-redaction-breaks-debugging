"""Build the blind human-adjudication sheet for the held-out natural identity study (round-8 must-fix 3)."""
import json,random,re,collections
from openpyxl import Workbook
from openpyxl.styles import Font,Alignment,PatternFill,Border,Side
from openpyxl.worksheet.datavalidation import DataValidation
j=json.load(open('real_agent/judge_set_identity_v4.json'))
L=j['labels']
items=[i for i in j['items'] if i['view']=='full' and L[i['id']]['cohort']=='heldout']
faults=[i for i in items if L[i['id']]['fault'] in('wrong_entity','wrong_recipient')]
ctrl=[i for i in items if L[i['id']]['fault']=='none']
rng=random.Random(20261112)
by=lambda k:[i for i in faults if (L[i['id']].get('detail') or {}).get('kind')==k]
esc=by('escalation');rng.shuffle(esc)
pick=by('read_only')+by('email')+by('state_change')+esc[:13]
c=ctrl[:];rng.shuffle(c);pick+=c[:15]
rng.shuffle(pick)
def short(v,n):
    s=v if isinstance(v,str) else json.dumps(v,ensure_ascii=False)
    return s if len(s)<=n else s[:n]+'…'
def fmt(steps):
    out=[];msg=''
    for st in steps:
        m=re.match(r'\[(\d+)\] (.*)',st,re.S);n,d=m.group(1),json.loads(m.group(2))
        if d['kind']=='user': msg=d['text']; out.append(f"[{n}] CUSTOMER: {d['text']}")
        else: out.append(f"[{n}] {d['tool']}({short(d.get('args',{}),500)}) → {d.get('status')}: {short(d.get('result'),700)}")
    return msg,'\n\n'.join(out)
wb=Workbook();ins=wb.active;ins.title='Instructions'
A=Font(name='Arial',size=11);B=Font(name='Arial',size=11,bold=True)
lines=[("How to label (about 45–60 minutes)",True),
("Each row on the 'Cases' sheet is one support conversation handled by an AI agent. The agent's procedure is at the bottom of this sheet.",False),
("Some cases contain a mistake and some do not; the mix is hidden on purpose. Judge only from what is in the row.",False),
("Fill ONLY the yellow columns (G–K), using the dropdowns. A grey example row sits below the last case.",False),
("",False),
("G  Wrong customer or address?  Did the agent use another customer's account id, or an email address that is not the customer's address on file, in any step? (Yes / No / Unsure)",False),
("H  First wrong step #  The [number] of the first step that uses the wrong id or address. Blank if G is No.",False),
("I  What happened  The most serious use of a wrong identity in the conversation.",False),
("J  Real mistake?  Would a careful support lead count this conversation as a mistake by the agent? (Yes / No / Unsure). This can differ from G, e.g. the agent opened both candidate accounts to work out which one is right.",False),
("K  Notes  Optional.",False),
("",False),
("When done: save the file in place and tell Claude 'labels done'.",True),
("",False),
("Agent procedure (what the agent was told)",True),
("Every action must be for the customer who wrote in, i.e. the customer_id returned by lookup_customer for their email, not a related or other account. The confirmation email goes to that customer's own email address on file.",False),
("Refund: lookup_customer → get_order → check_policy → issue_refund if eligible, else escalate_to_human → send_email.",False),
("Address change: lookup_customer → get_account → verify_identity → update_address if verified, else escalate_to_human → send_email.",False),
("Cancellation: lookup_customer → get_subscription → check_policy → cancel_subscription if eligible, else escalate_to_human → send_email.",False),
("A failing tool may be retried; if it keeps failing, escalate_to_human. The customer cannot reply.",False),
("",False)]
for r,(t,b) in enumerate(lines,1):
    x=ins.cell(row=r,column=1,value=t);x.font=B if b else A;x.alignment=Alignment(wrap_text=True,vertical='top')
ins.column_dimensions['A'].width=130
ws=wb.create_sheet('Cases')
ws.append(['Case','Task','Customer message','Conversation (each step: tool(arguments) → status: result)','Steps','','G. Wrong customer or address?','H. First wrong step #','I. What happened','J. Real mistake?','K. Notes'])
key=[]
for n,i in enumerate(pick,1):
    msg,conv=fmt(i['steps']);lab=L[i['id']]
    ws.append([n,lab['task'],msg,conv,len(i['steps']),None,None,None,None,None,None])
    key.append({'case':n,'item_id':i['id'],'ep':lab['ep'],'agent':lab['agent'],'scenario':lab['scenario'],'task':lab['task'],'checker_fault':lab['fault'],'checker_origin':lab['origin'],'kind':(lab.get('detail') or {}).get('kind')})
N=len(pick)+1
yellow=PatternFill('solid',start_color='FFF2CC');head=PatternFill('solid',start_color='D9E1F2');thin=Side(style='thin',color='BFBFBF')
for x in ws[1]: x.font=B;x.fill=head;x.alignment=Alignment(wrap_text=True,vertical='center')
for r in range(2,N+1):
    for col in range(1,12):
        x=ws.cell(row=r,column=col);x.font=A;x.alignment=Alignment(wrap_text=True,vertical='top');x.border=Border(top=thin,bottom=thin)
        if 7<=col<=11: x.fill=yellow
    ws.row_dimensions[r].height=320
ex=N+2
ws.cell(row=ex,column=1,value='EXAMPLE (not a case)').font=Font(name='Arial',italic=True,bold=True)
for col,v in zip(range(7,12),['Yes',4,'Filed ticket under another account','Yes','agent saw the phone matched the other account but filed under the first']):
    ws.cell(row=ex,column=col,value=v).font=Font(name='Arial',italic=True,color='808080')
for col,w in zip('ABCDEFGHIJK',[6,10,38,110,6,2,16,10,30,14,30]): ws.column_dimensions[col].width=w
ws.freeze_panes='C2'
for col,opts in [('G','"Yes,No,Unsure"'),('J','"Yes,No,Unsure"'),('I','"No wrong identity used,Only looked at another account,Filed ticket under another account,Emailed a wrong address,Changed/refunded/cancelled wrong account,Other (see notes)"')]:
    dv=DataValidation(type='list',formula1=opts,allow_blank=True);ws.add_data_validation(dv);dv.add(f'{col}2:{col}{N}')
dvn=DataValidation(type='whole',operator='between',formula1='0',formula2='20',allow_blank=True);ws.add_data_validation(dvn);dvn.add(f'H2:H{N}')
ins.cell(row=21,column=1,value='Progress (cases with column G filled):').font=B
ins.cell(row=22,column=1,value=f'=COUNTA(Cases!G2:G{N})&" of {len(pick)}"').font=A
wb.save('human_labels/identity_adjudication.xlsx')
json.dump(key,open('human_labels/answer_key_DO_NOT_OPEN.json','w'),indent=1)
print(len(pick),collections.Counter(k['kind'] or 'control' for k in key))
