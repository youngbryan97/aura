import sys,json
sys.path.insert(0,"."); 
from core.learning.observed_procedure import work_observed_procedure as work, compare_checked_procedures as same
from core.learning.semantic_program_floor import *  # noqa
def table(cols,out,rows): return "Outcome: "+out+"\n"+",".join(cols+[out])+"\n"+"\n".join(",".join(map(str,r)) for r in rows)+"\n"
import random
def rows(f,ranges,n,seed):
    r=random.Random(seed); return [(*x,f(*x)) for x in ([r.choice(q) for q in ranges] for _ in range(n))]
taxi=table(["pickup charge","miles","price per mile"],"fare",[(4,3,2,10),(5,7,3,26),(3,12,2,27),(4,5,4,24),(6,9,3,33),(5,2,5,15),(3,8,4,35),(7,6,2,19)])
plumber=table(["hours","hourly rate","service fee"],"bill",[(2,60,45,165),(3,80,50,290),(1,75,40,115),(4,65,30,290),(5,70,55,405),(2,90,35,215),(6,55,60,390),(3,85,25,280)])
parcel=table(["pounds","price per pound","discount"],"cost",[(4,3,2,10),(9,2,5,13),(6,5,4,26),(8,4,7,25),(3,9,6,21),(7,6,8,34),(5,8,3,37),(10,3,9,21)])
got={}
for n,t in (("taxi",taxi),("plumber",plumber),("parcel",parcel)):
    d,s,a=work(t,f"/{n}.csv",apply=False); print(n,d,s); got[n]=a
    print("   ",json.dumps(a.get("program"))[:700])
for x,y in (("taxi","plumber"),("taxi","parcel")):
    d,s,p=same(got[x],got[y]); print(x,y,d,s); print("  ",{k:v for k,v in p.items() if k in("role_alignment","counterexample","same_structure","same_integer_polynomial","role_alignment_unique","checked_inputs")})
