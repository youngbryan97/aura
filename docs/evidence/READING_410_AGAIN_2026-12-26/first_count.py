"""Which of her readers, none of which asks a model, reads a question as it is written. Practice pools only."""
import os,sys,json,time,random,glob,csv,signal,asyncio
from collections import defaultdict
W=sys.argv[1]; sys.path.insert(0,W); os.chdir(W)
S='/tmp/reading_410'
os.environ.update(AURA_STATE_ROOT=S+'/st4',AURA_LOG_DIR=S+'/logs')
import logging; logging.disable(50)
import pyarrow.parquet as pq
from outside_bar import panel
random.seed(1221); B=str(panel.BENCH); G=B+'/g09/'
pool=defaultdict(list)
mini={x['input'].strip() for x in json.load(open(panel.DATA['bbeh_mini']))['examples']}
for f in sorted(glob.glob(G+'bbeh/**/task.json',recursive=True)):
    ex=[e for e in json.load(open(f))['examples'] if e['input'].strip() not in mini]
    pool['bbeh/'+f.split('/')[-2].replace('bbeh_','')]=[(e['input'],e['target']) for e in random.sample(ex,min(6,len(ex)))]
for f in sorted(glob.glob(B+'/bbh-src/**/*.json',recursive=True)):
    try: d=json.load(open(f))
    except ValueError: continue
    if isinstance(d,dict) and 'examples' in d and isinstance(d['examples'],list) and d['examples'] and 'input' in d['examples'][0]:
        pool['bbh/'+os.path.basename(f)[:-5]]=[(e['input'],e['target']) for e in random.sample(d['examples'],min(5,len(d['examples'])))]
for f in sorted(glob.glob(G+'math-train/*.parquet')):
    pool['math/'+f.split('/')[-1][:-14]]=[(r['problem'],r['solution'][-60:]) for r in random.sample(pq.read_table(f).to_pylist(),14)]
for f in ('murder_mystery','object_placements','team_allocation'):
    pool['musr/'+f]=[(r['narrative']+'\n\n'+r['question']+'\n'+str(r.get('choices','')),'') for r in random.sample(list(csv.DictReader(open(B+f'/gr/musr/{f}.csv'))),4)]
for f in ('calendar_scheduling','meeting_planning','trip_planning'):
    p=G+f'natural-plan/{f}.json'
    if os.path.exists(p):
        rows=list(json.load(open(p)).values()); k='prompt_0shot' if 'prompt_0shot' in rows[0] else 'prompt'; pool['plan/'+f]=[(r[k],'') for r in random.sample(rows,5)]
seen=json.dumps(json.load(open(panel.PANEL)))
for d in ('blocksworld','mystery_blocksworld'):
    t=panel.every_task(d); ids=[i for i in t if f'"{i}"' not in seen]; pool['planbench/'+d]=[(str(t[i].get('request') or t[i].get('query') or t[i]),'') for i in random.sample(ids,min(6,len(ids)))]
from core.reasoning.grid_puzzles import parse_grid_puzzle
from core.reasoning.positional_constraints import answer_positional_problem
from core.reasoning.proof_answer_solver import solve_strict_proof_prompt
from core.epistemics.checked_answer import checked_answer
from core.cognition.native_problem import native_directive_input,read_native_request
from core.conversation.arithmetic_check import requested_arithmetic_result
from core.reasoning.integer_divisibility import read_integer_divisibility,read_fixed_divisor_question
from core.reasoning.quantified_integer_problem import read_quantified_integer_problem
from core.reasoning.artifact_synthesis import synthesize_structured_artifact
from core.reasoning.game_planner import describes_a_game
from core.reasoning.mechanisms import arithmetic_question_value
from core.brain.tool_augmented_reasoning import read_equation_request
from interface.routes.chat_floor_analysis import read_explicit_floor_problem
R=dict(grid=parse_grid_puzzle,positional=answer_positional_problem,proof=solve_strict_proof_prompt,checked=checked_answer,directive=native_directive_input,native=read_native_request,arithmetic=requested_arithmetic_result,divisibility=read_integer_divisibility,divisor=read_fixed_divisor_question,quantified=read_quantified_integer_problem,artifact=synthesize_structured_artifact,arith_value=arithmetic_question_value,equation=read_equation_request,floor=read_explicit_floor_problem)
class T(Exception): pass
def al(*a): raise T()
signal.signal(signal.SIGALRM,al)
tot=defaultdict(int); out=open(S+'/reach.jsonl','w'); n=0; slow=defaultdict(float)
for d,items in pool.items():
    hit=defaultdict(int)
    for q,a in items:
        n+=1
        for k,f in R.items():
            b=time.time(); signal.alarm(8)
            try:
                r=f(q); r=asyncio.run(r) if asyncio.iscoroutine(r) else r
            except T: r=None; hit[k+':timeout']+=1
            except Exception as e: r=None; hit[k+':'+type(e).__name__]+=1  # noqa: BLE001 - whatever breaks a reader is written down as that
            finally: signal.alarm(0)
            slow[k]=max(slow[k],time.time()-b)
            if r not in (None,False,'',[],{}):
                hit[k]+=1; tot[k]+=1; out.write(json.dumps([d,k,q[-300:],str(r)[:400],a])+'\n')
    print(d,len(items),dict(hit),flush=True)
print('ALL',n,dict(tot)); print({k:round(v,1) for k,v in slow.items() if v>1})
