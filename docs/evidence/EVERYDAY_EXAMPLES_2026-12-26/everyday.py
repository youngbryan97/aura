"""Everyday jobs written with the eighteen operations, each run on the floor and beside plain Python."""
import sys,json,math,itertools
sys.path.insert(0,".")
from core.cognition.the_floor_she_stands_on import (A,BELOW,FST,IF,ISPAIR,L,LEFTOVER,LET,MINUS,N,NIL,NOTHING,OVER,PAIR,PLUS,Pair,SAME,SND,TIMES,V,Y,
                                                    as_list,build,how_long,run,steps_taken)
F=5_000_000
def fold(step,zero,over): # a loop over a list
    return A(Y("go",L("xs",IF(ISPAIR(V("xs")),A(step,FST(V("xs")),A(V("go"),SND(V("xs")))),zero))),over)
def go(term,*args):
    t=term
    for a in args: t=A(t,a)
    return t
def q(v): # numbers and lists as terms
    if isinstance(v,(list,tuple)):
        made=NIL
        for x in reversed(v): made=PAIR(q(x),made)
        return made
    return N(v)
def out(v): 
    return as_list(v) if not isinstance(v,int) else v
def show(name,term,args,expect):
    prog=build(term); whole=build(go(term,*map(q,args)))
    got=out(run(whole,fuel=F)); assert got==expect,(name,got,expect)
    print(json.dumps({"job":name,"answer":got if not isinstance(got,list) or len(got)<30 else "list","symbols":how_long(prog),"steps":steps_taken(whole,fuel=F)}))
    return got
AND=lambda a,b: IF(a,b,N(0)); OR=lambda a,b: IF(a,N(1),b); NOT=lambda a: IF(a,N(0),N(1))
# 1 split a bill: 76.20, 18.5 percent tip, five people; cents, tenths of a percent, rounded to the cent
bill=L("total",L("tip",L("people",OVER(PLUS(TIMES(TIMES(V("total"),PLUS(N(1000),V("tip"))),N(2)),TIMES(N(1000),V("people"))),TIMES(TIMES(N(1000),V("people")),N(2))))))
show("split a 76.20 bill five ways with an 18.5 percent tip",bill,(7620,185,5),round(7620*1185/1000/5))
# 2 leap year
leap=L("y",IF(SAME(LEFTOVER(V("y"),N(400)),N(0)),N(1),IF(SAME(LEFTOVER(V("y"),N(100)),N(0)),N(0),SAME(LEFTOVER(V("y"),N(4)),N(0)))))
for y in (1900,2000,2026,2028): show(f"is {y} a leap year",leap,(y,),int(y%4==0 and (y%100!=0 or y%400==0)))
# 3 put names in alphabetical order: a word is a list of letter numbers
before=Y("less",L("a",L("b",IF(ISPAIR(V("b")),IF(ISPAIR(V("a")),IF(BELOW(FST(V("a")),FST(V("b"))),N(1),IF(BELOW(FST(V("b")),FST(V("a"))),N(0),A(V("less"),SND(V("a")),SND(V("b"))))),N(1)),N(0)))))
insert=Y("ins",L("x",L("xs",IF(ISPAIR(V("xs")),IF(A(V("before"),FST(V("xs")),V("x")),PAIR(FST(V("xs")),A(V("ins"),V("x"),SND(V("xs")))),PAIR(V("x"),V("xs"))),PAIR(V("x"),NIL)))))
sort=L("list",LET("before",before,LET("ins",insert,fold(V("ins"),NIL,V("list")))))
names=["Maya","Omar","Ben","Lucia","Theo","Ana"]; nums=[[ord(c)for c in n] for n in names]
prog=build(sort); whole=build(go(sort,q(nums))); got=["".join(map(chr,as_list(w))) for w in as_list(run(whole,fuel=F))]; assert got==sorted(names),got
print(json.dumps({"job":"alphabetical order of six names","answer":got,"symbols":how_long(prog),"steps":steps_taken(whole,fuel=F)}))
# 4 brighten a picture: add 40 to every dot, no more than 255
dots=[(x*37+y*53)%256 for y in range(12) for x in range(12)]
bright=L("dots",fold(L("d",L("rest",PAIR(LET("n",PLUS(V("d"),N(40)),IF(BELOW(N(255),V("n")),N(255),V("n"))),V("rest")))),NIL,V("dots")))
show("brighten a picture of 144 dots",bright,(dots,),[min(255,d+40) for d in dots])
# 5 does a card number pass the check a shop's page does (Luhn); a made-up number
def luhn(ds): 
    t=0
    for i,d in enumerate(reversed(ds)): t+= d if i%2==0 else (2*d-9 if 2*d>9 else 2*d)
    return int(t%10==0)
card=L("digits",SAME(LEFTOVER(A(Y("go",L("ds",L("odd",IF(ISPAIR(V("ds")),PLUS(LET("d",FST(V("ds")),IF(V("odd"),LET("t",TIMES(N(2),V("d")),IF(BELOW(N(9),V("t")),MINUS(V("t"),N(9)),V("t"))),V("d"))),A(V("go"),SND(V("ds")),MINUS(N(1),V("odd")))),N(0))))),V("digits"),N(0)),N(10)),N(0)))
isbn=None
num=[int(c) for c in "79927398713"]; bad=[int(c) for c in "79927398731"]
show("typo check on 79927398713 (digits last to first)",card,(list(reversed(num)),),luhn(num)); show("the same with two digits swapped",card,(list(reversed(bad)),),luhn(bad))
# 6 shortest drive between two of six towns: try every road again until nothing gets shorter (Bellman-Ford over a list of roads)
roads=[(0,1,7),(0,2,9),(0,5,14),(1,2,10),(1,3,15),(2,3,11),(2,5,2),(3,4,6),(4,5,9)]
both=[r for a,b,w in roads for r in ((a,b,w),(b,a,w))]
best=L("roads",L("a",L("b",A(Y("far",L("at",L("left",IF(SAME(V("at"),V("b")),N(0),IF(SAME(V("left"),N(0)),N(9999),
  fold(L("r",L("rest",IF(SAME(FST(V("r")),V("at")),LET("d",PLUS(FST(SND(SND(V("r")))),A(V("far"),FST(SND(V("r"))),MINUS(V("left"),N(1)))),IF(BELOW(V("d"),V("rest")),V("d"),V("rest"))),V("rest")))),N(9999),V("roads"))))))),V("a"),N(5)))))
INF=9999
def far(at,left,b): return 0 if at==b else INF if left==0 else min([INF]+[w+far(c,left-1,b) for a,c,w in both if a==at])
show("shortest drive between two of six towns",best,(both,0,4),far(0,5,4))
# 7 who wins a small game with best play: take 1, 2 or 3 matches, whoever takes the last one wins
nim=Y("wins",L("n",IF(BELOW(V("n"),N(1)),N(0),OR(NOT(A(V("wins"),MINUS(V("n"),N(1)))),OR(IF(BELOW(V("n"),N(2)),N(0),NOT(A(V("wins"),MINUS(V("n"),N(2))))),IF(BELOW(V("n"),N(3)),N(0),NOT(A(V("wins"),MINUS(V("n"),N(3))))))))))
for n in (8,9,10): show(f"take 1, 2 or 3 of {n} matches: does the first player win",nim,(n,),int(n%4!=0))
# 8 how many times a word appears in a line
text=[len(w) and sum(ord(c)*31**i for i,c in enumerate(w)) for w in "the cat saw the dog and the dog ran".split()]
count=L("word",L("text",fold(L("w",L("n",PLUS(SAME(V("w"),V("word")),V("n")))),N(0),V("text"))))
show("how many times 'the' is in a line of nine words",count,(sum(ord(c)*31**i for i,c in enumerate("the")),text),3)
# 9 a mortgage year by year is only times and divide: a loan of 200000.00 at 6 percent, 1300 a month, after twelve months
loan=Y("owe",L("left",L("months",IF(SAME(V("months"),N(0)),V("left"),A(V("owe"),MINUS(PLUS(V("left"),OVER(TIMES(V("left"),N(5)),N(1000))),N(130000)),MINUS(V("months"),N(1)))))))
x=20_000_000
for _ in range(12): x=x+x*5//1000-130000
show("what is left of a 200,000 loan after a year at 6 percent, paying 1,300 a month (cents)",loan,(20_000_000,12),x)
