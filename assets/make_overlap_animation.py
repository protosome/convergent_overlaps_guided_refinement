from PIL import Image,ImageDraw,ImageFont
import math, random, os, subprocess
import numpy as np
W,H=1200,720
BG='#0a1324'; PANEL='#101e33'; EDGE='#263954'; TEXT='#f0f5fc'; MUTED='#a8bdd4'; DIM='#6c85a2'; A='#45d6dd'; B='#ffbc71'; V='#a99bff'; G='#74e2ad'; RED='#e97e91'
FONT='/usr/share/fonts/truetype/lato/'
fonts={}
def font(n,b=False):
    key=(n,b)
    if key not in fonts: fonts[key]=ImageFont.truetype(FONT+('Lato-Bold.ttf' if b else 'Lato-Regular.ttf'),n)
    return fonts[key]
def txt(d,x,y,s,n=24,c=TEXT,b=False,anchor='lt'):
    d.text((x,y),s,font=font(n,b),fill=c,anchor=anchor)
def line(d,p,c=EDGE,w=2): d.line(p,fill=c,width=w,joint='curve')
def box(d,xy,fill=PANEL,outline=EDGE,r=16,w=2): d.rounded_rectangle(xy,r,fill=fill,outline=outline,width=w)
def dot(d,x,y,r,c): d.ellipse((x-r,y-r,x+r,y+r),fill=c)
def arrow(d,p,c=DIM,w=3,head=10):
    line(d,p,c,w); x,y=p[-1]; u,v=p[-2]; a=math.atan2(y-v,x-u); d.polygon([(x,y),(x-head*math.cos(a-.5),y-head*math.sin(a-.5)),(x-head*math.cos(a+.5),y-head*math.sin(a+.5))],fill=c)
def pathdot(d,p,t,c=TEXT):
    lens=[math.hypot(q[0]-r[0],q[1]-r[1]) for r,q in zip(p,p[1:])]; dist=(t%1)*sum(lens)
    for (a,b),l in zip(zip(p,p[1:]),lens):
        if dist<=l: dot(d,a[0]+(b[0]-a[0])*dist/l,a[1]+(b[1]-a[1])*dist/l,5,c); return
        dist-=l

def mix(a,b,t):
    a=tuple(bytes.fromhex(a[1:])); b=tuple(bytes.fromhex(b[1:])); return tuple(round(x+(y-x)*t) for x,y in zip(a,b))
def chips(d,x,y,n,c,step=24,h=32,seed=0):
    rng=random.Random(seed)
    for i in range(n):
        box(d,(x+i*step,y,x+i*step+step-3,y+h),mix('#142339',c,.17+.60*rng.random()),None,5,1)
def track(d,x0,x1,y,c,reverse=False,h=32):
    tip=x0 if reverse else x1; start=x1 if reverse else x0; q=1 if not reverse else -1
    d.polygon([(start,y-h/2),(tip-q*19,y-h/2),(tip,y),(tip-q*19,y+h/2),(start,y+h/2)],fill=c)
def heat(d,x,y,values,cell=12):
    cols=[A,G,B,V]
    for j in range(4):
        for i,v in enumerate(values[:,j]):
            box(d,(x+i*cell,y+j*cell,x+i*cell+cell-2,y+j*cell+cell-2),mix('#1b2a40',cols[j],float(v)),None,2,1)
def matrix(d,x,y,seed,c,cell=9):
    rng=np.random.default_rng(seed); N=13
    m=rng.random((N,N)); m=(m+m.T)/2
    for i in range(N):
        for j in range(N):
            z=.94 if i==j else (m[i,j]**4)*.9
            if (i-j in [4,-4] and i%3!=0): z=max(z,.64)
            d.rectangle((x+j*cell,y+i*cell,x+(j+1)*cell-1,y+(i+1)*cell-1),fill=mix('#152338',c,z))
def ss(d,x,y,c,seed=0):
    # schematic secondary structure alphabet, not a predicted fold
    patterns=[('H',4),('C',3),('E',3),('C',2),('H',4)] if seed%2==0 else [('E',3),('C',2),('H',5),('C',3),('E',3)]
    for k,n in patterns:
        w=n*11
        if k=='H':
            pts=[(x+i,y+8*math.sin(i*.37)) for i in range(w+1)]; line(d,pts,c,4)
        elif k=='E': arrow(d,[(x,y),(x+w,y)],c,8,12)
        else: line(d,[(x,y),(x+w,y)],DIM,2)
        x+=w+5

def base_frame(stage,sub,progress):
    im=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(im)
    # subtle grid
    for x in range(0,W,40): line(d,[(x,0),(x,H)],'#0e192b',1)
    for y in range(0,H,40): line(d,[(0,y),(W,y)],'#0e192b',1)
    txt(d,44,26,'CONVERGENT OVERLAP DESIGN',17,A,True)
    txt(d,44,54,'Two proteins. One shared DNA region.',37,TEXT,True)
    txt(d,1156,35,'LOOPED TRANSFORMER',15,MUTED,True,'rt')
    txt(d,1156,59,'GUIDED REFINEMENT',15,DIM,False,'rt')
    line(d,[(44,105),(1156,105)],EDGE)
    txt(d,44,124,f'0{stage+1}',24,A,True); txt(d,94,122,sub,28,TEXT,True)
    box(d,(44,174,1156,605),'#0e1b2e',EDGE,18)
    names=['Condition','Refine','Decode','Evaluate','Search','Select']
    for i,n in enumerate(names):
        x=44+i*186; c=A if i==stage else (G if i<stage else DIM)
        line(d,[(x,653),(x+174,653)],EDGE,5)
        if i<stage: line(d,[(x,653),(x+174,653)],G,5)
        if i==stage: line(d,[(x,653),(x+174*progress,653)],A,5)
        txt(d,x,667,f'{i+1:02d}  {n}',17,c,i==stage)
    txt(d,44,704,'SCHEMATIC  /  NOT A MEASURED MODEL RUN',12,DIM,True,'lb')
    txt(d,1156,704,'protosome / convergent_overlaps_guided_refinement',12,DIM,False,'rb')
    return im,d

def footer(d,s): txt(d,600,624,s,18,MUTED,False,'mt')

def scene0(d,t):
    txt(d,76,197,'INPUTS',15,DIM,True)
    for y,c,name,seed in [(235,A,'Protein target A',2),(365,B,'Protein target B',3)]:
        txt(d,85,y,name,25,c,True); chips(d,85,y+42,15,c,25,34,seed)
        txt(d,85,y+86,'C-terminal amino acid window',16,MUTED)
    box(d,(85,493,465,576),'#14233a',EDGE,13)
    txt(d,105,506,'CONDITIONING',14,V,True); txt(d,105,533,'Length  •  identity goal  •  coding context',18,TEXT)
    for y in [287,417,533]:
        p=[(470,y),(520,y),(520,388),(575,388)]; arrow(d,p,DIM); pathdot(d,p,t*1.8,V)
    box(d,(585,230,1118,548),'#13233a',V,18)
    txt(d,851,252,'Encode the design problem',27,TEXT,True,'mt')
    txt(d,851,294,'Token + position embeddings',20,MUTED,False,'mt')
    for r in range(5):
        for i in range(18):
            z=(math.sin(i*1.3+r*.9+t*5)+1)/2
            box(d,(640+i*23,343+r*19,659+i*23,359+r*19),mix('#20334e',V,z*.77),None,3,1)
    txt(d,851,461,'Initial hidden state',23,V,True,'mt')
    txt(d,851,497,'Length and identity constraints condition refinement.',17,MUTED,False,'mt')
    footer(d,'Both target proteins define the problem before any DNA is proposed.')

rng=np.random.default_rng(17); probs=rng.dirichlet([1.4]*4,24); probs2=[probs, rng.dirichlet([1.4]*4,24), rng.dirichlet([1.4]*4,24)]
def scene1(d,t):
    k=min(2,int(t*3)); local=(t*3)%1
    txt(d,75,200,'RECURRENT DEPTH',15,DIM,True)
    for j in range(3):
        x=76+j*112; c=V if j==k else (G if j<k else DIM)
        box(d,(x,231,x+100,276),'#16253b',c,9); txt(d,x+50,254,f'Pass {j+1}',19,c,True,'mm')
    box(d,(77,302,284,444),'#14233a',EDGE,12)
    txt(d,180,317,'Hidden state',20,TEXT,True,'mt'); chips(d,96,359,8,V,21,23,3+k)
    txt(d,180,400,'+ step embedding',17,MUTED,False,'mt')
    p=[(284,374),(341,374)]; arrow(d,p,V); pathdot(d,p,local*2,V)
    box(d,(347,283,665,462),'#1b2746',V,15,3)
    txt(d,506,299,'SHARED BLOCK',16,V,True,'mt')
    box(d,(370,332,642,376),'#273456','#52608d',8); txt(d,506,354,'Self-attention + residual',19,TEXT,True,'mm')
    box(d,(370,391,642,435),'#273456','#52608d',8); txt(d,506,413,'Feed-forward + residual',19,TEXT,True,'mm')
    txt(d,506,473,'Same learned weights on every pass',16,V,False,'mt')
    p=[(665,374),(732,374)]; arrow(d,p,V); pathdot(d,p,local*2+.5,V)
    box(d,(738,283,1125,462),'#14233a',EDGE,15)
    txt(d,931,299,'Nucleotide probabilities',22,TEXT,True,'mt')
    for j,ch in enumerate('ACGT'): txt(d,765,343+j*21,ch,15,[A,G,B,V][j],True)
    prev=probs2[max(0,k-1)]; val=prev*(1-min(local*3,1))+probs2[k]*min(local*3,1)
    heat(d,792,340,val,13)
    txt(d,931,421,'Softmax over A / C / G / T',16,MUTED,False,'mt')
    p=[(931,462),(931,531),(180,531),(180,444)]
    if k<2:
        arrow(d,p,A,3); pathdot(d,p,local,A)
        box(d,(382,508,719,552),'#0e1b2e',None,5); txt(d,551,530,'Soft prediction feedback to next pass',18,A,True,'mm')
    else:
        arrow(d,[(931,462),(931,524)],G,3); txt(d,931,541,'Final probabilities to decoder',18,G,True,'mt')
    txt(d,665,243,'+ length, identity and coding context',16,MUTED,False,'mt')
    footer(d,'The network refines probabilities, rather than feeding back hard nucleotide calls.')

def scene2(d,t):
    txt(d,74,196,'FINAL PASS',15,V,True); heat(d,77,234,probs2[-1],13)
    txt(d,77,303,'DNA probability matrix',18,MUTED)
    p=[(410,268),(470,268)]; arrow(d,p,V); pathdot(d,p,t*2,V)
    box(d,(477,214,1124,320),'#192a40',G,15)
    txt(d,800,230,'Constrained Viterbi decoding',25,TEXT,True,'mt'); txt(d,800,269,'Highest-scoring valid path under coding constraints',19,G,False,'mt')
    arrow(d,[(800,320),(800,350)],G)
    # convergent geometry: both 3-prime ends in overlap, opposing directions
    x0,x1=390,810; y=420
    box(d,(x0,359,x1,539),'#193345','#2c7280',9)
    txt(d,600,368,'SHARED OVERLAP',15,A,True,'mt')
    track(d,110,810,418,A); track(d,390,1090,492,B,True)
    for x in range(404,800,20):
        line(d,[(x,437),(x,473)],mix('#193345',A,.32+.28*(math.sin(x+t*10)+1)/2),2)
    txt(d,110,378,"5′  coding strand A",19,A,True); txt(d,1090,519,"coding strand B  5′",19,B,True,'rt')
    txt(d,806,439,"3′",15,A,True,'rt'); txt(d,394,456,"3′",15,B,True)
    txt(d,600,566,'Terminal stops enforced  /  internal stops excluded',19,G,True,'mt')
    footer(d,'One nucleotide path must satisfy both convergent reading frames.')

def scene3(d,t):
    for i,(c,name,y) in enumerate([(A,'Protein A',230),(B,'Protein B',416)]):
        txt(d,75,y-31,name,21,c,True)
        box(d,(75,y,355,y+119),'#13243a',EDGE,12)
        txt(d,92,y+12,'Target vs candidate',17,MUTED,True)
        chips(d,92,y+45,11,c,22,21,4+i); chips(d,92,y+76,11,c,22,21,7+i)
        p=[(355,y+58),(401,y+58)]; arrow(d,p,c); pathdot(d,p,t*2+i*.5,c)
        box(d,(410,y,718,y+119),'#14233a',EDGE,12)
        txt(d,428,y+10,'S4PRED',18,c,True); txt(d,428,y+33,'Secondary-structure agreement',15,MUTED)
        ss(d,432,y+70,c,i); ss(d,432,y+96,c,i+1)
        # Independent structural proxy scores (no serial connection).
        box(d,(762,y-9,1124,y+128),'#14233a',EDGE,12)
        txt(d,778,y+4,'ESM',18,c,True); txt(d,778,y+34,'Contact-map',14,MUTED); txt(d,778,y+53,'similarity',14,MUTED)
        matrix(d,1000,y+6,4+i,c,8)
        matrix(d,885,y+6,6+i,c,8)
        txt(d,937,y+113,'Target',13,MUTED,False,'mt'); txt(d,1052,y+113,'Candidate',13,MUTED,False,'mt')
        # Labels avoid matrices overlapping the header.
    footer(d,'Predicted structural similarity is a computational proxy, not experimental validation.')

def scene4(d,t):
    txt(d,74,198,'CANDIDATE EVALUATION',15,DIM,True)
    labels=[('ESM contact similarity',.60,V),('Secondary structure',.15,A),('Substitution similarity',.15,B),('Positional identity',.10,G)]
    for j,(s,w,c) in enumerate(labels):
        y=235+j*66; txt(d,80,y,s,19,TEXT,True); txt(d,470,y,f'{w:.0%}',19,c,True,'rt'); box(d,(80,y+27,470,y+40),'#21324a',None,5); box(d,(80,y+27,80+390*w,y+40),c,None,5)
    txt(d,80,515,'Identity imbalance penalty',18,RED,True); txt(d,80,543,'Applied above the configured tolerance.',16,MUTED)
    arrow(d,[(485,390),(533,390)],V)
    box(d,(540,214,1119,560),'#13233a',EDGE,16)
    txt(d,829,232,'Outer optimization loop',26,TEXT,True,'mt')
    nodes=[(570,298,798,371,'Propose candidates',A),(862,298,1090,371,'Score both proteins',V),(862,431,1090,504,'Retain best pairs',G),(570,431,798,504,'Explore next window',B)]
    for x,y,X,Y,s,c in nodes:
        box(d,(x,y,X,Y),'#1a2c43',c,11); txt(d,(x+X)/2,(y+Y)/2,s,19,c,True,'mm')
    paths=[[(798,334),(862,334)],[(976,371),(976,431)],[(862,467),(798,467)],[(684,431),(684,371)]]
    for j,p in enumerate(paths): arrow(d,p,DIM); pathdot(d,p,t*2-j*.25,[A,V,G,B][j])
    txt(d,829,529,'Optional ESM-guided local proposals',16,MUTED,False,'mt')
    footer(d,'Default scoring weights shown; search settings and weights are configurable.')

def scene5(d,t):
    txt(d,75,199,'SELECTED CANDIDATE',15,G,True)
    box(d,(76,231,1124,462),'#122439','#336352',16)
    box(d,(390,259,810,414),'#193345','#2c7280',9)
    txt(d,600,270,'ONE SHARED DNA REGION',17,A,True,'mt')
    track(d,120,810,320,A); track(d,390,1080,385,B,True)
    for x in range(405,800,19): line(d,[(x,339),(x,366)],mix('#193345',G,.4+.4*(1+math.sin(x*.1-t*10))/2),2)
    txt(d,120,286,'Protein A coding direction',19,A,True); txt(d,1080,414,'Protein B coding direction',19,B,True,'rt')
    for i,(title,desc,c) in enumerate([('Coding validity','Both reading frames',G),('Sequence similarity','Each protein vs its target',A),('Structural proxies','S4PRED and ESM',V)]):
        x=76+i*352; box(d,(x,482,x+338,570),'#14233a',EDGE,12); txt(d,x+16,495,title,21,c,True); txt(d,x+16,532,desc,17,MUTED)
    footer(d,'A computational design candidate, not proof of folding or biological function.')

scenes=[scene0,scene1,scene2,scene3,scene4,scene5]
titles=['Specify two protein targets','Refine DNA predictions three times','Enforce joint coding validity','Evaluate the structural proxies','Rank and refine candidate pairs','Select a convergent overlap']
seconds=[3,5.4,3.6,4.2,4.0,3.8]; fps=10
os.makedirs('/tmp/overlap_frames',exist_ok=True)
idx=0
for stage,(fn,sec) in enumerate(zip(scenes,seconds)):
    n=round(sec*fps)
    for j in range(n):
        t=j/max(n-1,1); im,d=base_frame(stage,titles[stage],t); fn(d,t)
        if j==round(n*.65): im.save(f'/tmp/overlap_frames/preview{stage}.png')
        im.save(f'/tmp/overlap_frames/frame{idx:04d}.png'); idx+=1
print(idx)
