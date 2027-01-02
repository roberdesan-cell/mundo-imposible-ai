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
gap=[.35,.45,.60,.60,.35,.55,.12]; v=[np.zeros(int(.06*SR))]; st=[]; t=.06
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
SUB={(1,'tres'):'3',(1,'por'):'%',(1,'ciento'):'',(2,'nueve'):'9',(5,'treinta'):'35.000',(5,'y'):'',(5,'cinco'):'',(5,'mil'):'',(6,'noche...'):'noche…'}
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
ev={k:wt(w,l) for k,w,l in(('frena','frena',0),('tres','tres',1),('doble','doble',2),('tira','tira',2),('nueve','nueve',2),('traga','traga',3),('golpe','golpe',4),('mil','mil',5))}; ev['fin']=n/SR
cuts=[0]+[st[k][0]-min(.15,(st[k][0]-st[k-1][1])/2) for k in(1,2,3,4,5,6)]+[n/SR]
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
rug=lambda d,lo,hi:bp(r.standard_normal(int(d*SR)),lo,hi)
def cr(d,lo,hi,p=2.): return rug(d,lo,hi)*(q(d)/d)**p
def cae(d,lo,hi,k=2.): return rug(d,lo,hi)*np.exp(-q(d)*k)
fre=np.sin(2*np.pi*(190*q(1.1)-62*q(1.1)**2))*np.exp(-q(1.1)*2.2); add(fx,fre,ev['frena']-.05,.22); add(fx,boom(2.),ev['frena']-.05,1.)
olas=bp(r.standard_normal(n),180,1500)*(.55+.45*np.sin(2*np.pi*.17*x))**2; g=np.interp(x,[0,cuts[2],cuts[3],ev['traga'],cuts[4]-.05,cuts[4],cuts[6],cuts[6]+.1,n/SR],[.10,.10,.28,.75,1.1,0,0,.10,.10]); fx+=olas*g*.9
for c in(cuts[1]+1.,cuts[2],cuts[6]+.1): add(fx,whoosh(.6),c-.25,.14)
for k_ in('tres','doble','nueve'): y=q(.5); add(fx,np.sin(2*np.pi*880*y)*np.exp(-y*11),ev[k_]-.1,.07)
d=cuts[4]-cuts[3]; add(fx,cr(d,32,140,1.3),cuts[3],1.1)
d=cuts[5]-cuts[4]; add(fx,cr(d,30,110,1.5),cuts[4],1.1); add(fx,cr(d,200,1500,3.),cuts[4],.18)
for k_ in range(int(d/.5)): y=q(.06); add(fx,np.sin(2*np.pi*1100*y)*np.exp(-y*70),cuts[4]+k_*.5,.10)
d=cuts[6]-cuts[5]; add(fx,boom(3.),cuts[5],1.3); add(fx,cae(d,30,300,.45),cuts[5],1.2); add(fx,cae(d,300,2400,.9),cuts[5],.30)
mus*=np.interp(x,[0,cuts[5]-.1,cuts[5],cuts[6]-.2,cuts[6]],[1,1,.5,.4,1])
env=np.convolve(np.abs(v),np.ones(4800)/4800,'same'); duck=1-.5*np.clip(env/.06,0,1)
o=v*1.0+(mus+fx*.8)*duck; o=np.tanh(o*1.25)/1.1
wavfile.write(A+'mix.wav',SR,(np.clip(np.stack([o,o],1),-1,1)*32767).astype(np.int16))
