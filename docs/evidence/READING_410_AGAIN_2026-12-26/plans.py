"""The planning puzzles of the two draws: which are among the scored ones (by id alone), and for the others whether her plan is right."""
import asyncio,json,os,sys,glob
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.getcwd(),H]; import logging; logging.disable(50)
import draw; from outside_bar import panel; from outside_bar.grade import grade
rows=[json.load(open(f)) for f in glob.glob(os.path.expanduser('~/.aura/rlc-evidence/g12-whole-20261223/rows/*blocksworld*.json'))]
scored={str(r.get(k)) for r in rows for k in('id','question_id','item') if r.get(k)}; print(len(rows),'scored planning rows; id fields',sorted({k for r in rows for k in r if 'id' in k.lower()})[:8])
names={i.split(':')[-1] for i in scored}
for w in ('first','new'):
    ids=[(k,x) for k,_,_,x in draw.draw(w) if k.startswith('planbench')]; hit=[x for _,x in ids if x in scored or any(x==s or s.endswith(x) for s in scored)]
    print(w,len(ids),'puzzles,',len(hit),'of them scored', [x[:40] for _,x in ids][:2])

async def go():
    import again
    again.lend(); T={d:panel.every_task(d) for d in('blocksworld','mystery_blocksworld')}
    for w in ('first','new'):
        right=n=0
        for k,q,_,x in draw.draw(w):
            if not k.startswith('planbench') or x in scored or any(s.endswith(x) for s in scored): continue
            d=k.split('/')[1]; via,reply,_f=await again.one(q); n+=1; ok=bool(reply) and bool(grade(d,reply,T[d][x]['truth'])[0]); right+=ok
        print(w,'not scored:',right,'right of',n,flush=True)
asyncio.run(go())
