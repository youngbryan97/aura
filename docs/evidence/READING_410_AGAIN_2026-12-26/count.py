"""Counts of again.py: right, wrong and left open, by collection and by kind. argv: FILE... ; -v shows what was answered."""
import collections,json,os,re,sys
sys.path.insert(0,os.path.expanduser('~/.aura/worktrees/turn-worlds')); from outside_bar.grade import grade
from core.epistemics.checked_answer import checked_answer
from core.conversation.arithmetic_check import requested_arithmetic_result
def plain(t): return re.sub(r'[^a-z0-9 -]','',re.sub(r'\b(the|a|an)\b|\s',' ',t.lower())).split()
def says(reply,words):
    r,w=plain(reply),plain(words); return bool(w) and any(r[a:a+len(w)]==w for a in range(len(r)))
def fits(found,t):
    """Whether what she worked out is the answer on file: a word for each person asked about, or the last number."""
    if re.fullmatch(r'(yes|no|unknown)(, (yes|no|unknown))*',t):
        return [('unknown' if 'not settled' in s else 'no' if 'does not tell' in s else 'yes') for s in re.split(r'(?<=\.)\s+',found.strip())]==t.split(', ')
    return re.findall(r'-?\d+(?:\.\d+)?',found)[-1:]==[t]
def visits(text): return [(a.split(' and visit')[0],int(d)) for a,d in re.findall(r'(?:Visit|visit|Arrive in|Arriving in) ([^\n]*?) (?:and visit (?:it|[^\n]*?) )?for (\d+) days?',text)]
def plan(kind,reply,t):
    """A time is right where it is the one on file, a trip where it is the same towns for as many days in the same order, a day of meetings where it meets as many people."""
    if kind=='calendar_scheduling': return 'right' if says(reply.split('\n')[0].replace(':',' '),t.split('time:')[-1].replace(':',' ')) else 'WRONG'
    if kind=='trip_planning': return 'right' if visits(reply)==visits(t)!=[] else 'WRONG'
    return 'right' if len(re.findall(r'You meet',reply))==len(re.findall(r'You meet',t))>0 else 'WRONG'
def judge(r,options):
    t=r['target'].strip(); c=r['kind'].split('/')[0]
    if not r['answered']:
        if r['via'].startswith('error'): return 'error'
        if r['found']: return ('right' if fits(' '.join(f.split(': ',1)[1] for f in r['findings']),t) else 'WRONG')+', worked out and left to be worded'
        for ask in (checked_answer,requested_arithmetic_result):  # two of the first fourteen, which answer a bare sum in chat
            if (x:=ask(r['whole'])) not in (None,'',False): return 'right' if grade('math500',f'\\boxed{{{getattr(x,"candidate",x)}}}',t)[0] else 'WRONG'
        return 'open'
    reply=r['reply']
    if c=='plan': return plan(r['kind'].split('/')[1],reply,t)
    if c=='math' and 'boxed' not in reply: reply=re.split(r'\.\s+Every word of the question was read',reply)[0]  # her answer, without the sentence that says how it was found
    if c=='math': return 'right' if grade('math500',reply if 'boxed' in reply else f'\\boxed{{{reply}}}',t)[0] or says(reply.split('\n')[0],t) else 'WRONG'
    if re.fullmatch(r'\([A-Z]\)',t) and options:
        if t in reply: return 'right'
        named=[k for k,v in options.items() if says(reply,v)]; return 'right' if named==[t[1]] else 'WRONG'
    if c=='bbeh' and grade('bbeh_mini',f'The answer is: {reply}',t)[0]: return 'right'
    if not re.search(r'\w',t): return 'right' if reply.split('\n')[0].split()==t.split() else 'WRONG'
    return 'right' if says(reply,t) else 'WRONG'
v='-v' in sys.argv; rows=[json.loads(l) for f in sys.argv[1:] if f!='-v' for l in open(f)]
os.chdir(os.path.expanduser('~/.aura/worktrees/turn-worlds')); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import draw
Q={w:draw.draw(w) for w in {next(w for w in ('first','new','closed') if os.path.basename(f).startswith(w)) for f in sys.argv[1:] if f!='-v'}}; q=Q.popitem()[1]
by=collections.defaultdict(collections.Counter); tot=collections.Counter()
for r in sorted(rows,key=lambda r:r['n']):
    if r['kind'].split('/')[0] in('musr','planbench'): w='answered, graded later' if r['answered'] else 'open'
    else: r['whole']=q[r['n']][1]; w=judge(r,dict(re.findall(r'^\(([A-Z])\) (.+)$',q[r['n']][1],re.M)))
    by[r['kind']][w]+=1; tot[w]+=1
    if v and (w[:5]=='WRONG' or 'left to be' in w or r['kind'][:4]=='math' and w!='open'): print(w,r['kind'],r['via'],'|',r['target'][:50],'|',(r['reply'] or ' '.join(r['findings']))[-150:].replace('\n',' / '))
for k,c in by.items():
    if set(c)!={'open'}: print(f'  {k:46}',dict(c))
print(len(rows),dict(tot),'kinds with nothing answered:',sum(set(c)=={'open'} for c in by.values()),'of',len(by),'; slowest',max(r['s'] for r in rows))
