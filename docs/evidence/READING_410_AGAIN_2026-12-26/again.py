"""What her own parts make of each question with no language model. argv: first|new PART OF OUT. Run from a checkout.
Nothing is written out of MuSR's or PlanBench's questions, or of her answers to them: some of them are in the scored runs."""
import asyncio,json,os,random,sys,time
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.getcwd(),H]; which,part,of,out=(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]) if len(sys.argv)>4 else ('first',0,1,'')
import logging; logging.disable(50)
import draw
import core.learning.procedures_from_solved_examples as P
B=os.path.expanduser('~/.aura/g12-clean/data/procedures/kept_from_solved_examples.json')
book=P.ProcedureBook.from_json(json.load(open(B))); book.steps=P.kept_steps_from(B,book); P.kept_procedure_book=lambda *a,**k: book
sys.path.insert(0,os.path.expanduser('~/.aura/rlc-evidence/reading-a-new-kind-20261223'))
from with_her_library import lend as _lend
def lend():
    try: _lend()
    except ModuleNotFoundError as e: print('this version has no',e.name,flush=True)  # the version of 21 December, which had no such reader
from core.language.english_grammar import prewarm_binding_grammars,held
from core.epistemics.checked_answer import answer_from_calculation
from core.cognition.native_problem import read_native_request,work_out_native_problem,OBSERVED_PROBLEM_CHARS
from core.conversation.supporting_evidence import checked_specialist_observations,complete_supported_reply
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from core.runtime.turn_outcome import TurnOutcome,bind_turn
from interface.routes import chat_supporting_evidence as C
async def nothing(_): return None
C.keep_what_her_library_says=nothing
async def one(said):
    if (c:=answer_from_calculation(said)) is not None: return 'calculation',str(getattr(c,'text',c)),[]
    if (note:=read_native_request(said)) is not None:
        x=await work_out_native_problem(note,within_s=6.0,source_roots=('x',),max_chars=OBSERVED_PROBLEM_CHARS); return 'native',x.text if x and x.complete else None,[]
    t=TurnOutcome(origin='user_chat')
    with bind_turn(t),bind_turn_evidence_custody(session_id='x',turn_id=t.turn_id):
        await C.record_computational_support(said); return 'support',complete_supported_reply(said),[o['producer'][:40]+': '+o['observation'][:200] for o in checked_specialist_observations()]
KNOWN='Every valve is either open or closed. If the red valve is open, the blue valve is closed. The red valve is open. Is the blue valve open?'
async def main():
    rows=draw.draw(which)
    if part==0: print(which,len(rows),'questions; the first record is in the draw:',*draw.the_same(draw.draw('first'),H+'/first_count.jsonl'),flush=True)
    b=time.time(); lend(); await asyncio.to_thread(prewarm_binding_grammars); assert held(),'no grammar'
    via,reply,found=await one(KNOWN); assert reply or found or os.environ.get('BEFORE_IT_COULD'); print('known case answered',bool(reply or found),round(time.time()-b,1),'s',flush=True)
    done=set()
    if os.path.exists(out): done={json.loads(l)['n'] for l in open(out)}
    with open(out,'a') as f:
        for n in range(part,len(rows),of):
            if n in done: continue
            k,q,a,x=rows[n]; b=time.time()
            try: via,reply,found=await asyncio.wait_for(one(q),30)
            except Exception as e: via,reply,found='error '+type(e).__name__,None,[]  # noqa: BLE001 - whatever breaks a reader is written down as that
            r=dict(n=n,kind=k,via=via,answered=bool(reply),found=len(found),s=round(time.time()-b,2))
            if k.split('/')[0] not in('musr','planbench'): r|=dict(reply=(reply or '')[-6000 if k[:5]=='plan/' else -400:],findings=found,target=a,asked=q[-260:] if reply or found else '')
            f.write(json.dumps(r)+'\n'); f.flush()
    print(part,'done',flush=True)
if __name__=='__main__': asyncio.run(main())
