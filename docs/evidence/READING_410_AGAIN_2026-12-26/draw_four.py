"""The questions: 'first' is the draw of 21 December over again (seed 1221, checked against its own record); 'new' is a draw of the same size and make-up, none of them in the first."""
import csv,functools,glob,json,os,random
from collections import defaultdict
import pyarrow.parquet as pq
from outside_bar import panel
from outside_bar.grade import last_boxed
@functools.lru_cache(maxsize=None)
def draw(which):
    rng=random.Random({'first':1221,'new':20261226,'closed':2026122621,'fourth':2026122713}[which]); B=str(panel.BENCH); G=B+'/g09/'; pool=defaultdict(list); taken={q for w in {'first':(),'new':('first',),'closed':('first','new'),'fourth':('first','new','closed')}[which] for _,q,_,_ in draw(w)}
    def some(rows,n,q):  # rows are drawn by place, so the first draw comes out as it did
        if which!='first': rows=[r for r in rows if q(r) not in taken]
        return rng.sample(rows,min(n,len(rows)))
    mini={x['input'].strip() for x in json.load(open(panel.DATA['bbeh_mini']))['examples']}
    for f in sorted(glob.glob(G+'bbeh/**/task.json',recursive=True)):
        ex=[e for e in json.load(open(f))['examples'] if e['input'].strip() not in mini]
        pool['bbeh/'+f.split('/')[-2].replace('bbeh_','')]=[(e['input'],e['target'],'') for e in some(ex,6,lambda e:e['input'])]
    for f in sorted(glob.glob(B+'/bbh-src/**/*.json',recursive=True)):
        try: d=json.load(open(f))
        except (OSError, ValueError): continue  # not JSON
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
@functools.lru_cache(maxsize=None)
def open_ones(kind,most=None):
    """The questions of a kind that may be read while building: in none of the four draws, and not in BBEH Mini, which draw() never holds."""
    shut={q for w in('first','new','closed','fourth') for _,q,_,_ in draw(w)}; B=str(panel.BENCH); c,k=kind.split('/')
    if c=='bbeh':
        mini={x['input'].strip() for x in json.load(open(panel.DATA['bbeh_mini']))['examples']}
        f=[f for f in glob.glob(B+'/g09/bbeh/**/task.json',recursive=True) if f.split('/')[-2].replace('bbeh_','')==k][0]
        rows=[(e['input'],e['target']) for e in json.load(open(f))['examples'] if e['input'].strip() not in mini]
    elif c=='math': rows=[(r['problem'],last_boxed(r['solution']) or '') for r in pq.read_table([f for f in glob.glob(B+'/g09/math-train/*.parquet') if f.split('/')[-1][:-14]==k][0]).to_pylist()]
    elif c=='plan':
        d=list(json.load(open(B+f'/g09/natural-plan/{k}.json')).values()); p='prompt_0shot' if 'prompt_0shot' in d[0] else 'prompt'; rows=[(r[p],str(r.get('golden_plan',''))) for r in d]
    else: raise ValueError(kind)
    return [r for r in rows if r[0] not in shut][:most]
