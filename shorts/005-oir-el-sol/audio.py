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
gap=[.45,.40,.75,.55,.35,.55,.95]; v=[np.zeros(int(.06*SR))]; st=[]; t=.06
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
SUB={(1,'cien'):'100',(2,'ocho'):'8',(2,'catorce'):'14',(3,'ocho'):'8',(5,'catorce'):'14'}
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
ev={k:wt(w,l) for k,w,l in(('cien','cien',1),('luz','luz',2),('minutos','minutos',2),('sonido','sonido',2),('catorce','catorce',2),('apaga','apaga',3),('oscuras','oscuras',3),('sigue','seguirías',5),('apagado','apagado',5),('silencio','silencio',6))}; ev['fin']=n/SR; ev['calla']=ev['silencio']-.12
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
# rugido del Sol: graves + crepitar, hasta que calla
nn=n; lento=np.interp(x,np.arange(0,x[-1]+1,.35),r.uniform(.72,1.,len(np.arange(0,x[-1]+1,.35))))
ro=bp(r.standard_normal(nn),38,130)*1.0+bp(r.standard_normal(nn),130,420)*.42+bp(r.standard_normal(nn),420,1600)*.10
ro+=np.sin(2*np.pi*46*x+2.5*np.sin(2*np.pi*.9*x))*.10+np.sin(2*np.pi*69*x+3*np.sin(2*np.pi*.63*x))*.07
P0=[(0,1.),(.9,1.),(1.6,.75),(cuts[1],.75),(cuts[1]+.3,1.05),(ev['cien'],1.25),(cuts[2]-.1,1.),(cuts[2]+.2,.55),(cuts[3],.6),(ev['oscuras']-.1,.75),(ev['oscuras']+.2,1.2),(cuts[5],.95),(ev['apagado'],1.15),(cuts[6],.85),(ev['calla']-.25,.45),(ev['calla'],0),(n/SR,0)]
g=np.interp(x,[p[0] for p in P0],[p[1] for p in P0]); ro*=g*lento
add(fx,boom(2.2),0,.9)
for c in(cuts[1],cuts[2],cuts[5]): add(fx,whoosh(.5),c-.25,.16)
y=q(.5); add(fx,np.sin(2*np.pi*880*y)*np.exp(-y*11),ev['cien']-.1,.07); add(fx,np.sin(2*np.pi*1320*y)*np.exp(-y*9),ev['minutos']-.1,.08)
add(fx,boom(2.2),ev['oscuras']-.15,1.1)
mus*=np.where(x<ev['calla'],1,0)
env=np.convolve(np.abs(v),np.ones(4800)/4800,'same'); duck=1-.55*np.clip(env/.06,0,1)
o=v*1.0+(mus*.7+fx*.8+ro*.85)*duck; o[:240]*=np.linspace(0,1,240); o=np.tanh(o*1.25)/1.1
wavfile.write(A+'mix.wav',SR,(np.clip(np.stack([o,o],1),-1,1)*32767).astype(np.int16))
