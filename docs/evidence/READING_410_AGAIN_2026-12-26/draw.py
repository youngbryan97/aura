"""The questions: 'first' is the draw of 21 December over again (seed 1221, checked against its own record); 'new' is a draw of the same size and make-up, none of them in the first."""
import csv,glob,json,os,random,sys
from collections import defaultdict
import pyarrow.parquet as pq
from outside_bar import panel
from outside_bar.grade import last_boxed
def draw(which):
    rng=random.Random(1221 if which=='first' else 20261226); B=str(panel.BENCH); G=B+'/g09/'; pool=defaultdict(list); taken=set() if which=='first' else {q for _,q,_,_ in draw('first')}
    def some(rows,n,q):  # rows are drawn by place, so the first draw comes out as it did
        if which!='first': rows=[r for r in rows if q(r) not in taken]
        return rng.sample(rows,min(n,len(rows)))
    mini={x['input'].strip() for x in json.load(open(panel.DATA['bbeh_mini']))['examples']}
    for f in sorted(glob.glob(G+'bbeh/**/task.json',recursive=True)):
        ex=[e for e in json.load(open(f))['examples'] if e['input'].strip() not in mini]
        pool['bbeh/'+f.split('/')[-2].replace('bbeh_','')]=[(e['input'],e['target'],'') for e in some(ex,6,lambda e:e['input'])]
    for f in sorted(glob.glob(B+'/bbh-src/**/*.json',recursive=True)):
        try: d=json.load(open(f))
        except ValueError: continue
        if isinstance(d,dict) and 'examples' in d and isinstance(d['examples'],list) and d['examples'] and 'input' in d['examples'][0]:
            pool['bbh/'+os.path.basename(f)[:-5]]=[(e['input'],e['target'],'') for e in some(d['examples'],5,lambda e:e['input'])]
    for f in sorted(glob.glob(G+'math-train/*.parquet')):
        pool['math/'+f.split('/')[-1][:-14]]=[(r['problem'],last_boxed(r['solution']) or '',r['solution'][-60:]) for r in some(pq.read_table(f).to_pylist(),14,lambda r:r['problem'])]
    whole=lambda r:r['narrative']+'\n\n'+r['question']+'\n'+str(r.get('choices',''))
    for f in ('murder_mystery','object_placements','team_allocation'):
        pool['musr/'+f]=[(whole(r),'','') for r in some(list(csv.DictReader(open(B+f'/gr/musr/{f}.csv'))),4,whole)]
    for f in ('calendar_scheduling','meeting_planning','trip_planning'):
        p=G+f'natural-plan/{f}.json'
        if os.path.exists(p):
            rows=list(json.load(open(p)).values()); k='prompt_0shot' if 'prompt_0shot' in rows[0] else 'prompt'; pool['plan/'+f]=[(r[k],str(r.get('golden_plan','')),'') for r in some(rows,5,lambda r:r[k])]
    seen=json.dumps(json.load(open(panel.PANEL)))
    for d in ('blocksworld','mystery_blocksworld'):
        t=panel.every_task(d); ids=[i for i in t if f'"{i}"' not in seen]; put=lambda i:str(t[i].get('request') or t[i].get('query') or t[i])
        pool['planbench/'+d]=[(put(i),'',i) for i in some(ids,6,put)]
    return [(k,q,a,x) for k,v in pool.items() for q,a,x in v]
def the_same(rows,record):
    """Whether what the first count wrote down of its questions (their last 300 characters) is in this draw, kind by kind."""
    have={(k,q[-300:]) for k,q,_,_ in rows}; was=[json.loads(l) for l in open(record)]
    return sum((d,q) in have for d,_,q,_,_ in was),len(was)
