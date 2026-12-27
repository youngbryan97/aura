"""Four blocks and a hand. Every goal there is, the puzzle under random names, and the same with one move taken away. Truth by counting."""
import sys,json,random,string,time,itertools,statistics
sys.path.insert(0,"."); 
from core.cognition import finite_state_abstraction as H
B="ABCD"
def settle(on,held):  # on: block -> what it is on (block or table)
    return (tuple(sorted(on.items())),held)
def moves(s):
    on,held=dict(s[0]),s[1]; clear=[b for b in on if b not in on.values()]; m={}
    if held is None:
        for b in clear:
            rest={k:v for k,v in on.items() if k!=b}
            m[f"pick up {b}" if on[b]=="table" else f"unstack {b} from {on[b]}"]=settle(rest,b)
    else:
        m[f"put down {held}"]=settle({**on,held:"table"},None)
        for b in clear: m[f"stack {held} on {b}"]=settle({**on,held:b},None)
    return m
start=settle({b:"table" for b in B},None); seen={start:moves(start)}; edge=[start]
while edge:
    s=edge.pop()
    for t in seen[s].values():
        if t not in seen: seen[t]=moves(t); edge.append(t)
order=sorted(seen,key=str); name={s:f"place {i}" for i,s in enumerate(order)}
goals=[s for s in order if s[1] is None]
def world(goal,drop=None):
    st={}
    for s in order:
        if s==goal: st[name[s]]={"observation":"done","owner":"hers","terminal":1}
        else: st[name[s]]={"observation":"not done","owner":"hers","transitions":{a:name[t] for a,t in seen[s].items() if (s,a)!=drop}}
    return {"start":name[start if goal!=start else order[1]],"states":st}
def renamed(r,w,acts=None):
    def new(ns):
        f=set()
        while len(f)<len(ns): f.add("".join(r.choices(string.ascii_lowercase,k=6)))
        f=sorted(f); r.shuffle(f); return dict(zip(ns,f))
    st=w["states"]; s=new(sorted(st)); a=acts or new(sorted({x for v in st.values() for x in v.get("transitions",{})})); o=new(["done","not done"]); rows=[]
    for n,v in st.items():
        row={**v,"observation":o[v["observation"]]}
        if "transitions" in v: t=[(a[x],s[y]) for x,y in v["transitions"].items()]; r.shuffle(t); row["transitions"]=dict(t)
        rows.append((s[n],row))
    r.shuffle(rows); return {"start":s[w["start"]],"states":dict(rows)},a
def ways(goal):  # how many ways to swap the blocks about leave the goal as it was
    on=dict(goal[0]); return sum(all(({**dict(zip(B,p)),"table":"table"})[on[b]]==on[dict(zip(B,p))[b]] for b in B) for p in itertools.permutations(B))
def far(w):  # fewest moves to the end from every place, worked outward
    st=w["states"]; d={n:0 for n,v in st.items() if v.get("terminal") is not None}; grew=True
    while grew:
        grew=False
        for n,v in st.items():
            k=[d[y]+1 for y in v.get("transitions",{}).values() if y in d]
            if k and (n not in d or min(k)<d[n]): d[n]=min(k); grew=True
    return d
model=H.FiniteObservationWorld.model_validate; r=random.Random(20261226); T={}; times=[]; right=wrong=0; most=0
def ask(A,C):
    a,b=model(A),model(C); t=time.perf_counter()
    try: act,obs=H.discover_finite_correspondences(a,b,{},{},discover_actions=True)
    except H.AmbiguousActionCorrespondence as x: return "several",[x.kind,x.target_action,list(x.source_candidates)],time.perf_counter()-t
    except ValueError as x: return ("none" if "no action correspondence" in str(x) else "gave up: "+str(x)),None,time.perf_counter()-t
    return "one",(act,obs,a,b),time.perf_counter()-t
print(len(order),"places",len(goals),"goals",sum(len(m) for m in seen.values()),"moves")
for g in goals:
    A=world(g); C,acts=renamed(r,A); she,more,t=ask(A,C); times.append(t); truth="one" if ways(g)==1 else "several"
    T[truth,she]=T.get((truth,she),0)+1
    if she=="one":
        act,obs,a,b=more; back={v:k for k,v in acts.items()}
        ok=all(back[x]==y for x,y in act.items()) and len(act)==len(acts)
        c=H.transfer_finite_abstraction(a,H.abstract_finite_world(a),b,None,act,observation_correspondence=obs); d=far(C); most=max(most,max(d.values()))
        ok=ok and all(c["outcomes"][c["class_by_state"][n]][1]==d[n] for n in d) and all(d[C["states"][n]["transitions"][x]]==d[n]-1 for n in d if d[n] for x in c["optimal_actions"][c["class_by_state"][n]])
        right+=ok; wrong+=not ok
    s=r.choice([x for x in order if x!=g and len(seen[x])>1]); C2,_=renamed(r,world(g,(s,r.choice(sorted(seen[s]))))); she,_,t=ask(A,C2); times.append(t); T["none",she]=T.get(("none",she),0)+1
print({str(k):v for k,v in T.items()},"pairings and carried plans right",right,"wrong",wrong,"longest shortest plan",most,"ms middle",round(statistics.median(times)*1000,1),"most",round(max(times)*1000,1))
# the one in the paper: a tower of four, and the published disguise
g=settle({"A":"B","B":"C","C":"D","D":"table"},None); A=world(g)
word={"pick up":"attack","put down":"succumb","stack":"overcome","unstack":"feast"}
acts={a:" ".join([word["pick up" if a.startswith("pick") else "put down" if a.startswith("put") else a.split()[0]]]+[x for x in a.split() if x in B or x=="from"]) .replace("overcome A B","overcome A from B") for v in A["states"].values() for a in v.get("transitions",{})}
import re
acts={a:(re.sub(r"^overcome (.) (.)$",r"overcome \1 from \2",x)) for a,x in acts.items()}
C,_=renamed(r,A,acts); she,more,t=ask(A,C); print(she,round(t*1000,1),"ms"); 
if she=="one": print({v:k for k,v in more[0].items() if k.startswith(("attack A","succumb A","overcome A from B","feast A from B"))} , all(acts[v]==k for k,v in more[0].items()),len(more[0]))
