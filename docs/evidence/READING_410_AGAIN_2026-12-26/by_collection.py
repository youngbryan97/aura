"""Counts of one set by collection, with and without the questions a builder may have read. argv: SET NAME [seen_ids.json]. No question is shown."""
import collections,glob,io,contextlib,json,os,re,sys
E=os.path.dirname(os.path.abspath(__file__)); w,name=sys.argv[1:3]; seen=set(json.load(open(sys.argv[3]))) if len(sys.argv)>3 else set()
files=sorted(glob.glob(f'{E}/{w}_{name}_[0-9].jsonl')); sys.argv=['count4.py',*files]
src=open(f'{E}/count4.py').read(); ns={'__file__':f'{E}/count4.py','__name__':'c'}
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()): exec(compile(src,'count4.py','exec'),ns)
blocks=open(f'{E}/{w}_{name}_blocks.txt').read() if os.path.exists(f'{E}/{w}_{name}_blocks.txt') else ''
out={False:collections.defaultdict(collections.Counter),True:collections.defaultdict(collections.Counter)}; slow=[]
for r in sorted(ns['rows'],key=lambda r:r['n']):
    c=r['kind'].split('/')[0]
    if c=='planbench': j='block puzzle' if r['answered'] else 'open'
    elif c=='musr': j='answered' if r['answered'] else 'open'
    else:
        r['whole']=ns['q'][r['n']][1]; j=ns['judge'](r,dict(re.findall(r'^\(([A-Z])\) (.+)$',r['whole'],re.M)))
        if r['kind']=='plan/meeting_planning' and not r['answered'] and r['found']: j='plan to be read by hand'
    j='right' if j.startswith('right') else 'wrong' if j.startswith('WRONG') else j
    if j!='open': slow.append(r['s'])
    out[False][c][j]+=1
    if r['n'] not in seen: out[True][c][j]+=1
for without,by in out.items():
    if without and not seen: break
    tot=sum(by.values(),collections.Counter()); print(w,name,'without the',len(seen),'that may have been read:' if without else 'all:',dict(tot))
    for c,n in by.items(): print(f'   {c:10} of {sum(n.values()):3}',dict(n))
slow.sort(); print('   seconds an answer took: half under',slow[len(slow)//2],'slowest',slow[-1],'|',blocks.strip())
