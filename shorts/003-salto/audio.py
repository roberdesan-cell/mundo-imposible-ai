"""Monta la voz, saca tiempos por palabra y mezcla musica/efectos sintetizados. Uso: audio.py cb|kk"""
import numpy as np,json,sys,re,difflib,os
from scipy.io import wavfile
from scipy.signal import resample_poly,butter,sosfilt
A=os.path.dirname(os.path.abspath(__file__))+'/assets/'; SR=48000
L=open(A+'../voz.txt').read().strip().split('\n'); SP=float(sys.argv[2]) if len(sys.argv)>2 else 1.
def load(f):
    sr,a=wavfile.read(f); a=a.astype(float)/(32768 if a.dtype==np.int16 else 1); return resample_poly(a,SR,sr)
def trim(a):
    e=np.convolve(np.abs(a),np.ones(480)/480,'same'); i=np.where(e>.012)[0]; return a[max(i[0]-900,0):i[-1]+2400]
if SP!=1:
    import subprocess
    for i in range(7): subprocess.run(['ffmpeg','-y','-loglevel','error','-i',f'{A}cb{i}.wav','-af',f'atempo={SP}',f'{A}ct{i}.wav'],check=True)
P=[trim(load(A+f"{'ct' if SP!=1 else 'cb'}{i}.wav")) for i in range(7)]
gap=[.16,.30,.85,.30,.40,.22,.35]; v=[np.zeros(int(.06*SR))]; st=[]; t=.06
for a,g in zip(P,gap):
    a=a/np.sqrt((a[np.abs(a)>.02]**2).mean())*.13; st.append((t,t+len(a)/SR)); v+=[a,np.zeros(int(g*SR))]; t+=len(a)/SR+g
v=np.concatenate(v); n=len(v); wavfile.write(A+'voz.wav',SR,(np.clip(v,-1,1)*32767).astype(np.int16))
from faster_whisper import WhisperModel
m=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=4)
W=[w for s in m.transcribe(resample_poly(v,1,3).astype(np.float32),language='es',word_timestamps=True)[0] for w in s.words]
print('OIDO:',' '.join(w.word.strip() for w in W))
nz=lambda s:re.sub(r'\W','',s.lower()); K=[];
for i,l in enumerate(L): K+=[(w,i) for w in l.split()]
sm=difflib.SequenceMatcher(None,[nz(k[0]) for k in K],[nz(w.word) for w in W],autojunk=False); T=[None]*len(K)
for b in sm.get_matching_blocks():
    for j in range(b.size): T[b.a+j]=(W[b.b+j].start,W[b.b+j].end)
print('coinciden',sum(x is not None for x in T),'/',len(T))
for i,l in enumerate(L): # huecos: interpolar dentro de la frase
    ix=[j for j,k in enumerate(K) if k[1]==i]; a,b=st[i]; j=0
    while j<len(ix):
        if T[ix[j]] is None:
            e=j
            while e<len(ix) and T[ix[e]] is None: e+=1
            s0=T[ix[j-1]][1] if j else a; s1=T[ix[e]][0] if e<len(ix) else b; tot=sum(len(K[x][0]) for x in ix[j:e])+1e-6; c=s0
            for x in ix[j:e]: d=(s1-s0)*len(K[x][0])/tot; T[x]=(c,c+d); c+=d
            j=e
        else: j+=1
SUB={(1,'cuarenta'):'',(1,'y'):'',(1,'cinco'):'45',(2,'metro'):'1,20',(2,'un'):'',(2,'veinte.'):'metros.',(3,'dos'):'2,70',(3,'metros'):'metros.',(3,'setenta.'):'',(4,'veinte'):'20',(6,'ochocientos'):'800',(6,'veinte'):'20'}
caps=[];cur=[]
def flush():
    global cur
    if cur: caps.append(cur); cur=[]
for j,(w,i) in enumerate(K):
    if cur and (K[j-1][1]!=i or len(cur)>=3 or sum(len(x[0]) for x in cur)+len(w)>15): flush()
    d=SUB.get((i,w),w); d=='' or cur.append([d.strip('.,:').upper() if w not in('¿Y',) else 'Y',T[j][0],T[j][1]])
    if re.search(r'[.,:?!]$',w): flush()
flush()
for c in caps:
    for a,b in zip(c,c[1:]): a[2]=b[1]
C=[{'a':c[0][1],'b':0,'w':c} for c in caps]
for a,b in zip(C,C[1:]): a['b']=min(b['a'],a['w'][-1][2]+.5)
C[-1]['b']=n/SR
wt=lambda s,i:next(T[j][0] for j,k in enumerate(K) if k[1]==i and nz(k[0])==s)
ev={'tierra':st[1][0],'cm':wt('cuarenta',1),'marte':wt('marte',2),'metro':wt('metro',2),'luna':wt('luna',3),'dosm':wt('dos',3),'jupiter':st[4][0],'menos':wt('menos',4),'fobos':wt('fobos',5),'salto':wt('salto',6)-.1,'nocrees':wt('no',6),'fin':n/SR}
cuts=[0]+[(st[k-1][1]+st[k][0])/2 for k in(1,2,3,4,5)]+[n/SR]
print(ev)
json.dump({'cuts':cuts,'caps':C,'ev':ev},open(A+'T.json','w'),ensure_ascii=False)
print('cortes',[round(x,2) for x in cuts])
# ---- musica y efectos propios
r=np.random.default_rng(0); x=np.arange(n)/SR; bp=lambda a,lo,hi:sosfilt(butter(2,[lo,hi],'band',fs=SR,output='sos'),a)
mus=np.zeros(n)
for k,(f,g) in enumerate([(55,.5),(82.4,.35),(110,.25),(130.8,.16),(164.8,.13),(246.9,.06)]):
    mus+=g*np.sin(2*np.pi*f*x+.8*np.sin(2*np.pi*(.07+.03*k)*x))*(.7+.3*np.sin(2*np.pi*(.11+.02*k)*x+k))
mus=mus*(.55+.45*x/x[-1])*.075
def add(b,s,t0,g):
    i=max(int(t0*SR),0); e=min(i+len(s),len(b)); b[i:e]+=s[:e-i]*g
q=lambda d:np.arange(int(d*SR))/SR
boom=lambda d=1.8:np.sin(2*np.pi*(34*q(d)+18*(1-np.exp(-q(d)*7))/7*2))*np.exp(-q(d)*2.6)
def whoosh(d=.7): y=q(d); return bp(r.standard_normal(len(y)),300,2600)*np.sin(np.pi*y/d)**3
fx=np.zeros(n)
add(fx,boom(),0,.35); add(fx,whoosh(1.2),.1,.20)
gol=lambda:bp(r.standard_normal(int(.16*SR)),60,420)*np.exp(-q(.16)*26)
V0=(2*9.81*.45)**.5
for t0,g in((ev['tierra']+.55,9.81),(ev['tierra']+2.0,9.81),(ev['marte']-.35,3.71),(ev['luna']+.05,1.62),(ev['jupiter']+1.3,24.79),(ev['jupiter']+2.35,24.79),(ev['jupiter']+3.4,24.79)):
    add(fx,whoosh(.35),t0-.12,.10); add(fx,gol(),t0+2*V0/g,1.1)
for c in cuts[1:-1]: add(fx,whoosh(.5),c-.25,.20)
for k in('cm','metro','dosm','menos'): y=q(.5); add(fx,np.sin(2*np.pi*880*y)*np.exp(-y*11),ev[k],.07)
add(fx,boom(2),ev['fobos'],.5); d=ev['nocrees']-ev['salto']; y=q(d); add(fx,np.sin(2*np.pi*(150*y+60*d/np.pi*(1-np.cos(np.pi*y/d))))*np.sin(np.pi*y/d)**2,ev['salto'],.07)
y=q(3); add(fx,sum(np.sin(2*np.pi*f*y)*np.exp(-y*(1.2+.3*i))*np.minimum(y/.01,1) for i,f in enumerate((523,659,784,1047))),(ev['salto']+ev['nocrees'])/2-.3,.06)
add(fx,whoosh(1.1),ev['nocrees']+.5,.22)
env=np.convolve(np.abs(v),np.ones(4800)/4800,'same'); duck=1-.45*np.clip(env/.06,0,1)
o=v*1.0+(mus+fx*.8)*duck; o[-int(.12*SR):]*=np.linspace(1,0,int(.12*SR)); o=np.tanh(o*1.25)/1.1
wavfile.write(A+'mix.wav',SR,(np.clip(np.stack([o,o],1),-1,1)*32767).astype(np.int16))
