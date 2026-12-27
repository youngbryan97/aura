"""For each kind of question she left blank: which of her registered readers take it when each is asked by itself, and whether it came to anything."""
import collections,json,os,sys,logging
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.getcwd(),H]; logging.disable(50)
import draw, interface.routes.chat_supporting_evidence, core.cognition.native_problem
import core.cognition.her_ways_of_thinking as W
from core.language.english_grammar import prewarm_binding_grammars
prewarm_binding_grammars(); rows=draw.draw('first')
blank=[json.loads(l) for x in (0,1) for l in open(f'{H}/first_{x}.jsonl')]; blank=[r['n'] for r in blank if not(r['answered'] or r['found'])]
import time; print(len(W._READ_WORDS),len(W._NATIVE_SURFACES),W._READ_WORDS and [a for a in dir(next(iter(W._READ_WORDS.values()))) if a[0]!='_'],flush=True)
got=collections.defaultdict(collections.Counter); end=time.time()+75
for n in blank:
    if time.time()>end: print('stopped at',n); break
    k,q,_,_=rows[n]
    for name,read in W._NATIVE_SURFACES.items():
        try: v=read(q)
        except Exception: v=None  # noqa: BLE001 - whatever breaks a reader is written down as that
        if v: got[k]['whole: '+name]+=1
for k in sorted(got): print(k,dict(got[k]))
print('taken by none of the whole-message readers:',len({rows[n][0] for n in blank}-set(got)),'kinds')
