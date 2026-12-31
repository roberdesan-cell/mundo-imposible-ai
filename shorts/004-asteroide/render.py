"""Short 4: el asteroide de los dinosaurios a escala, visto desde una playa a 22 km."""
import sys,json,subprocess,os; AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(AQUI,'../../motor'))
from render import *
A2=AQUI+'/assets/'; YH=1090.; KM=62.; DI=10. # horizonte y píxeles por km en el plano del asteroide
AM=(255,210,50); C3=lambda *a:np.array(a,F32)
def ruido(n,s,r,m='wrap'): q=gaussian_filter(r.standard_normal((n,n)).astype(F32),s,mode=m); return q/q.std()
def roca(N=1240):
    f=A2+'roca.npy'
    if os.path.exists(f): return np.load(f)
    r=np.random.default_rng(12); y,x=np.mgrid[0:N,0:N].astype(F32); u=(x-N/2)/(N*.44); v=(y-N/2)/(N*.44); th=np.arctan2(v,u)
    b=1+.035*np.sin(2*th+.6)+.028*np.sin(3*th+2.1)+.016*np.sin(5*th+.4)+.010*np.sin(9*th+1.7)+.006*np.sin(17*th)
    rh=np.hypot(u,v)/b; z=np.sqrt(np.clip(1-rh*rh,0,1)); h=craters(N,31)*2.0+craters(N,8)*.8
    for s,a in((2,.8),(5,2.2),(13,6),(34,17),(80,34)): h+=ruido(N,s,r)*a
    gy,gx=np.gradient(h); nx=u*.95-gx*.55*z; ny=v*.95-gy*.55*z; q=np.sqrt(nx*nx+ny*ny+z*z+1e-4); L=C3(-.66,-.52,.54)
    li=np.clip((nx*L[0]+ny*L[1]+z*L[2])/q,0,1); al=1+.10*ruido(N,28,r)+.05*ruido(N,3,r)
    c=(li*1.05+.045)[...,None]*al[...,None]*C3(.34,.40,.47); a=np.clip((1-rh)*N*.44/1.6+.5,0,1)
    out=np.dstack([c,a,v]).astype(F32); np.save(f,out); return out
def everest():
    r=np.random.default_rng(5); w,h=1560,560; x=np.arange(w); d=np.abs(x-780)/780.
    def fr(s): n=np.zeros(w); [n.__iadd__(gaussian_filter(r.standard_normal(w),q)*q**.5*k) for q,k in((70,1.),(28,.8),(11,.62),(4,.45),(1.5,.3))]; return n
    top=np.clip(1-d,0,1)**1.12*h*.985+fr(0)*30*np.clip(d*6,0,1)*np.clip(1-d,0,1)
    y=np.mgrid[0:h,0:w][0]; a=np.clip(y-(h-top[None,:])+.5,0,1); H2=np.zeros((h,w),F32)
    for s,k in((40,30),(16,15),(6,6.5),(2.2,2.6)): H2+=gaussian_filter(r.standard_normal((h,w)).astype(F32),(s*1.7,s*.8))*s*k*.16
    gy,gx=np.gradient(H2); ar=780+np.cumsum(gaussian_filter(r.standard_normal(h),9)*3.2)+np.arange(h)*.22; lado=-.02-.34*np.tanh((x[None,:]-ar[:,None]+H2*2.5)/26); sh=np.clip(.58+lado-gx*.85+gy*.25,.10,1.15); sn=np.clip((h*.70-y+H2*4)/60,0,1)[...,None]
    c=sh[...,None]*(sn*C3(1.,.97,.94)+(1-sn)*C3(.46,.42,.40)); return np.dstack([c,a[...,None]]).astype(F32)
def curva(P,n=14): # Catmull-Rom cerrada
    P=np.array(P,float); o=[]
    for i in range(len(P)):
        a,b,c,d=P[i-1],P[i],P[(i+1)%len(P)],P[(i+2)%len(P)]
        for t in np.linspace(0,1,n,endpoint=False): o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.array(o)
def dino(): # saurópodo de cuello largo, de perfil, mirando a la derecha y hacia arriba
    cu=curva([(20,300),(110,262),(205,214),(285,180),(355,172),(420,160),(470,110),(498,52),(520,18),(548,8),(580,20),(584,32),(552,38),(536,54),(522,104),(500,170),(462,216),(410,246),(330,256),(250,258),(180,270),(110,290)])
    m=np.zeros((430,620),np.uint8); f=lambda p:cv2.fillPoly(m,[(np.array(p)*16).astype(np.int32)],255,cv2.LINE_AA,4); f(cu)
    for x,w,k in((236,24,-7),(300,25,9),(394,22,-8),(450,22,10)): f(curva([(x-w,215),(x+w,215),(x+w*.72+k,320),(x+w*.8+k,404),(x-w*.8+k,404),(x-w*.62+k,320)],8))
    a=cv2.GaussianBlur(m,(0,0),.8).astype(F32)/255; g=gaussian_filter(a,9); gy,gx=np.gradient(g); l=np.clip(.20-gx*9-gy*13,.03,1.)
    return np.dstack([l[...,None]*C3(.34,.44,.50)*1.3,a]).astype(F32)
def palma(sd,h=720):
    r=np.random.default_rng(sd); m=np.zeros((h+160,760),np.uint8); X=lambda t:380+70*math.sin(t*1.5)*(1 if sd%2 else -1)
    for i in range(120): t=i/119; cv2.circle(m,(int(X(t)*16),int((h+150-t*(h-90))*16)),int((15-6*t)*16),255,-1,cv2.LINE_AA,4)
    c=np.array([X(1.),240.])
    for a in np.linspace(-205,25,13)+r.normal(0,5,13):
        L=r.uniform(210,300); p=[]; 
        for q in np.linspace(0,1,26): p.append(c+[math.cos(math.radians(a))*L*q,math.sin(math.radians(a))*L*q+190*q*q])
        p=np.array(p); cv2.polylines(m,[(p*16).astype(np.int32)],False,255,5,cv2.LINE_AA,4)
        for k in range(2,26):
            d=p[k]-p[k-1]; n=np.array([-d[1],d[0]])/np.hypot(*d); d=d/np.hypot(*d); l=62*math.sin(math.pi*(k/26)**.7)+8
            for s in(-1,1): e=p[k]+n*s*l*.55+d*l*.75+[0,l*.35]; cv2.line(m,tuple((p[k]*16).astype(int)),tuple((e*16).astype(int)),255,3,cv2.LINE_AA,4)
    a=cv2.GaussianBlur(m,(0,0),.7).astype(F32)/255; return np.dstack([a[...,None]*C3(.055,.075,.060),a]).astype(F32)
def pega(im,s,x,y,k=1.,esc=1.):
    if esc!=1: s=cv2.resize(s,None,fx=esc,fy=esc,interpolation=cv2.INTER_AREA if esc<1 else cv2.INTER_LINEAR)
    n,m=s.shape[:2]; x0,y0=int(round(x)),int(round(y)); X0,Y0,X1,Y1=max(x0,0),max(y0,0),min(x0+m,W),min(y0+n,H)
    if X1<=X0 or Y1<=Y0: return
    q=s[Y0-y0:Y1-y0,X0-x0:X1-x0]; a=q[...,3:4]*k; im[Y0:Y1,X0:X1]=im[Y0:Y1,X0:X1]*(1-a)+q[...,:3]*a
def init():
    r=np.random.default_rng(3); G['roca']=roca(); G['ever']=everest(); G['dino']=dino(); G['pal']=[palma(1),palma(2,620)]; G['earth']=rd('e_earth_atmos_2048.jpg'); G['stars']=cv2.resize(rd('ns.jpg'),(3840,1920))
    c=cv2.imread(A+'e_earth_clouds_1024.png',-1).astype(F32)[...,3]/255; G['cl']=(np.clip(cv2.resize(c,(2048,1024))-.12,0,1)**1.15)[...,None]
    N=1024; G['ola']=[ruido(N,s,r) for s in(2.2,6.)]; q=sum(ruido(N,s,r)*k for s,k in((5,.35),(14,.6),(38,1.),(90,1.1))); G['nube']=np.clip((q-.55)/1.9,0,1)
    G['esp']=sum(ruido(N,s,r)*k for s,k in((1.6,.5),(4,.8),(12,1.),(34,.9)))
def rep(t,x,y): N=t.shape[0]; return cv2.remap(t,np.mod(x,N-1).astype(F32),np.mod(y,N-1).astype(F32),cv2.INTER_LINEAR)
def cielo(t,luz=0.):
    y,x=np.mgrid[0:int(YH),0:W].astype(F32); u=(y/YH)[...,None]; im=C3(.62,.36,.16)*(1-u)**1.0+C3(.86,.80,.70)*u
    im+=np.exp(-((x+60)**2+(y-620)**2)/520.**2)[...,None]*C3(.10,.24,.34)
    d=(YH-y)+26; n=rep(G['nube'],x*150/d*.9+t*5+300,42000/d); k=(n*np.clip((d-40)/120,0,1)*.85)[...,None]; return im*(1-k)+C3(.97,.96,.95)*k
def mar(im,t,cy,luz):
    y,x=np.mgrid[int(YH):H,0:W].astype(F32); d=(y-YH)+2; z=9000/d; X=(x-540)*z/260
    w=rep(G['ola'][0],X*7+t*9,z*30+t*16)*np.clip(d/60,0,1)+rep(G['ola'][1],X*3-t*6,z*13+t*9)*.8; ry=np.clip(2*YH-y+w*(3+d*.10),0,YH-1); rx=np.clip(x+w*(1+d*.03),0,W-1)
    re=cv2.remap(im[:int(YH)],rx,ry,cv2.INTER_LINEAR); f=np.clip(.80-d/900,.30,.8)[...,None]; c=re*f*.88+C3(.30,.22,.07)*(1-f)+(np.clip(w-1.5,0,1)*.22)[...,None]
    # orilla y arena
    yo=1510+16*np.sin(x/170+.6)+9*np.sin(x/61+t*.5)+11*math.sin(t*.9); s=np.clip((y-yo)/3,0,1)[...,None]; g=rep(G['esp'],x*1.4,(y-1400)*2.6); m=np.clip(1-(y-yo)/80,0,1)[...,None]
    ar=(C3(.45,.62,.76)*(1-.40*m)+(g*.028)[...,None])*(1-.25*np.clip((y-1600)/500,0,1)[...,None]); c=c*(1-s)+ar*s
    e=np.exp(-((y-yo+5+rep(G['esp'],x*2,y*2)*4)/7)**2)[...,None]; im[int(YH):]=c*(1-e*.8)+C3(.95,.95,.93)*e*.8; return im
def rsz(n): q=G['roca']; return np.dstack([cv2.resize(q[...,:3],(n,n),interpolation=cv2.INTER_AREA),cv2.resize(q[...,3:],(n,n),interpolation=cv2.INTER_AREA)])
def ast(im,cx,ym,R,cal=1.,al=1.):
    """asteroide con ym = borde inferior; cal = brillo del plasma"""
    n=max(int(R/.44),4); s=rsz(n); cy=ym-R
    if cal>0:
        y,x=np.mgrid[0:H,0:W].astype(F32); u=(x-cx)/R; v=(y-cy)/R; rr=np.hypot(u*.97,v); ab=np.clip(v*.8+.35,0,1)
        g=np.exp(-np.clip(rr-1,0,9)*5.)*ab*(rr>.9); im+=(g*cal)[...,None]*C3(.22,.55,1.0)*.95; g=np.exp(-np.clip(rr-1,0,9)*17.)*ab; im+=(g*cal)[...,None]*C3(.55,.8,1.)*.6
    c=s[...,:3].copy(); v=s[...,4:5]; c+=np.clip(v-.30,0,1)**1.6*C3(.10,.42,1.15)*1.5*cal*(.35+c*2.); c=c*.90+C3(.70,.55,.42)*.10
    pega(im,np.dstack([c,s[...,3]*al]),cx-n/2,cy-n/2)
def playa(t,ym,cam=(0,0,1.),cal=1.,ev=0.,din=True,luz=0.,choque=0.):
    im=np.zeros((H,W,3),F32); im[:int(YH)]=cielo(t); R=DI/2*KM; ast(im,560,ym,R,cal)
    if ev>0: e=G['ever']; k=8.85*KM/(e.shape[0]*.985); pega(im,e,300-780*k,YH-e.shape[0]*k,ev,k)
    hz=np.exp(-((np.arange(H,dtype=F32)-YH)/60.)**2)[:,None,None]*.35; hz[int(YH):]=0; im=im*(1-hz)+C3(.88,.84,.76)*hz
    im[int(YH):]=0; im=mar(im,t,YH,luz)
    j=ym-YH
    if j>-60: # agua que empieza a saltar
        y,x=np.mgrid[0:H,0:W].astype(F32); n=rep(G['esp'],x*1.3,y*1.6+t*30); a=np.exp(-((x-560)/(R*.62))**4)*np.exp(-np.clip(YH-y,0,999)/np.maximum(9+7*n,3))*(y<YH+4)*np.clip((j+60)/60,0,1); im=im*(1-a[...,None]*.9)+C3(.93,.97,1.)*a[...,None]*.9
    p1,p2=G['pal']; pega(im,p1,-330,760+4*math.sin(t*.8)); pega(im,p2,650,930+3*math.sin(t*.9+1))
    if din: pega(im,G['dino'],70,1285,1.,.80)
    return im
def zoom(im,x,y,z):
    if z<=1.001: return im
    return cv2.warpAffine(im,np.array([[z,0,W/2-z*x],[0,z,H/2-z*y]],F32),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def e0(t,d,T): im=playa(t*.35,YH+4); p=t/d; return zoom(im,540,960-30*p,1+.05*p)
def e1(t,d,T): return playa(t*.35+1,YH+4,ev=float(ss(1.55,2.05,t)))
def camara2(t,d): k=float(ss(.9,2.2,t)); return 540,960+(610-960)*k,1+.55*k
def e2(t,d,T): return zoom(playa(t*.35+2,YH+4),*camara2(t,d))
# --- corte de la atmósfera: 100 km = 1000 px, a tiempo real
S3=10.; Y0=1290.
def pos3(t): v=20.; an=math.radians(60); s=v*t; return s*math.cos(an),100-s*math.sin(an)
def t3(t,T): return t-(T['ev']['cruza']-T['cuts'][3])
def e3(t,d,T):
    y,x=np.mgrid[0:H,0:W].astype(F32); a=(Y0-y)/S3; im=G['stars'][:,1500:1500+W]*np.clip(a/90,0,1)[...,None]*.8; q=np.exp(-np.clip(a,0,None)/21)[...,None]; im=im+q*C3(.95,.60,.28)+np.exp(-np.clip(a,0,None)/7)[...,None]*C3(.10,.22,.34)
    n=rep(G['nube'],x*1.2,(y-1150)*9); k=np.exp(-((a-7)/3.2)**2)*n*.8; im=im*(1-k[...,None])+k[...,None]*.97
    m=np.clip(y-Y0,0,1)[...,None]; w=rep(G['ola'][1],x*.9+t*8,(y-Y0)*2.6); im=im*(1-m)+(C3(.42,.27,.09)*np.exp(-np.clip(y-Y0,0,None)/420)[...,None]+(w*.012)[...,None])*m
    u=min(t3(t,T),5.75); X,h=pos3(max(u,-.4)); px,py=250+X*S3,Y0-h*S3; dx,dy=math.cos(math.radians(60)),math.sin(math.radians(60))
    al=(x-px)*dx+(y-py)*dy; pe=np.abs(-(x-px)*dy+(y-py)*dx); de=float(np.clip(1.15-h/95,.05,1)); lar=np.clip(-al/900,0,1); es=(al<20)*np.exp(-(pe/(38+30*lar))**2)*(1-lar)**2*np.clip(np.exp(-np.clip(a,0,None)/45)*1.5,0,1)
    im=im+es[...,None]*C3(.30,.62,1.1)*1.1; rr=np.hypot(al,pe)/50; im=im+(np.exp(-np.clip(rr-1,0,9)*2.4)*np.clip(al/50+.6,0,1)*de)[...,None]*C3(.4,.75,1.2)
    s=rsz(114); c=s[...,:3]*1.2+np.clip(s[...,4:5],0,1)*C3(.1,.45,1.1)*de; pega(im,np.dstack([c,s[...,3]*np.clip((Y0-(np.arange(114)[:,None]+py-57))/2,0,1)]),px-57,py-57)
    j=t3(t,T)-5.55
    if j>0: g=np.exp(-(((x-px)/(120+900*j))**2+((y-Y0)/(120+700*j))**2)); im=im+g[...,None]*C3(1.2,1.6,2.)*1.6
    return im
def e4(t,d,T): # golpe visto desde la playa: destello y bola de fuego
    im=playa(t*.6+3,YH+4+min(t,1)*0,cal=1.,din=True) if t<.05 else playa(t*.6+3,-3000,cal=0.)
    y,x=np.mgrid[0:H,0:W].astype(F32); R=330+330*(1-math.exp(-t*.9)); n=rep(G['esp'],(x-560)*430/R+500,(y-YH)*430/R+300+t*26); n2=rep(G['nube'],(x-560)*300/R+200,(y-YH)*300/R+t*18)
    rr=np.hypot(x-560,(y-YH)*1.05)/R+n*.030; a=(np.clip((1-rr)*R/9,0,1)*(y<YH))[...,None]; ca=np.clip(1.25-rr*.75-n2*.65+n*.10,0,1.4)[...,None]*(1-.35*float(ss(.6,3,t))); f=np.concatenate([np.clip(ca*1.9-1.25,0,1),np.clip(ca*1.5-.42,0,1.1),np.clip(ca*1.6,.05,1.25)],-1)
    im=im*(1-a)+f*a; gl=np.exp(-np.clip(rr-1,0,9)*2.2)*(1-a[...,0]); im=im*(1-.42*float(ss(0,.8,t)))+gl[...,None]*C3(.16,.42,.85)*.9
    # el reflejo en el agua y las siluetas a contraluz
    b=np.exp(-((x-560)/(R*1.1))**2)*np.exp(-np.clip(y-YH,0,None)/230)*(y>=YH)*(y<1500)*(1+.35*rep(G['ola'][0],x*.7,(y-YH)*3.+t*20)); im+=b[...,None]*C3(.10,.38,.80)*.8
    pega(im,G['pal'][0],-330,760); pega(im,G['pal'][1],650,930); q=G['dino'].copy(); q[...,:3]*=.35; pega(im,q,70,1285,1.,.80)
    k=16*math.exp(-t*1.1); im=cv2.warpAffine(im.astype(F32),np.array([[1.03,0,k*math.sin(t*77)-16],[0,1.03,k*math.cos(t*63)-28]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE)
    return im+math.exp(-t*3.6)*1.0
# --- ola de 1.500 m a escala: 0,56 px por metro
S5=.56; B5=1240.
def e5(t,d,T):
    y,x=np.mgrid[0:H,0:W].astype(F32); u=y/B5; im=(C3(.30,.24,.22)*(1-u)[...,None]+C3(.34,.50,.72)*u[...,None]); n=rep(G['esp'],x*.7+t*8,y*.9); im+=(n*.018)[...,None]
    sube=float(ss(-.1,.95,t)); alt=1500*S5*sube; mv=18*t
    fr=600-mv-190*np.clip((B5-y)/max(alt,1),0,1)**2.4+150*np.clip((y-B5+190)/190,0,1)**2*-1   # cara de la ola: cóncava, con la cresta adelantada
    top=B5-alt-26*np.sin((x-fr)/210)*0+np.clip((x-520+mv)/600,0,1)*34+rep(G['esp'],x*.8+t*70,y*0+40)*5
    a=np.clip((x-fr)/2,0,1)*np.clip((y-top)/2,0,1)*(y<B5+60); p=np.clip((B5-y)/max(alt,1),0,1); est=rep(G['esp'],(x-fr)*.75+80,y*.22-t*95); es2=rep(G['ola'][1],(x-fr)*1.4,y*.35-t*120)
    ag=C3(.34,.27,.10)*(.55+.95*p)[...,None]+(est*.045+es2*.03)[...,None]*C3(1.,1.,.85); ag*=(.62+.5*np.exp(-np.clip(x-fr,0,None)/230))[...,None]; ag+=(np.clip(est-1.0,0,1.5)*.24*(.3+p))[...,None]
    im=im*(1-a[...,None])+ag*a[...,None]
    # espuma en la cresta
    dc=np.minimum(np.abs(x-fr)+np.clip((.86-p)/.30,0,3)*75,np.where(x>fr-30,np.abs(y-top),999)); f=np.clip(1.25-dc/np.maximum(26+13*est,7),0,1)*(y<B5)*(y>top-14)*(x>fr-45)*sube; ne=np.exp(-np.hypot((x-(fr-30))/170,(y-(top+30))/110)**2)*(p>.55)*np.clip(.55+n*.4,0,1)*sube*.8; f=np.maximum(f,ne)[...,None]; im=im*(1-f)+C3(.97,.96,.93)*f
    m=np.clip(y-B5,0,1)[...,None]; im=im*(1-m)+(C3(.22,.26,.30)*np.exp(-(y-B5)/520)[...,None]+(rep(G['esp'],x*1.1,(y-B5)*3)*.012)[...,None])*m; e=np.exp(-((y-B5+n*7)/20)**2)*np.clip((x-fr+130)/90,0,1); im=im*(1-e[...,None]*.85)+.93*e[...,None]*.85
    # torre de 828 m
    k=S5/2; tw=torre828(); pega(im,tw,215-130*k,B5-tw.shape[0]*k,1.,k); return vign(im,.3)
def torre828():
    if 'tw' in G: return G['tw']
    hp,wp=1656,260; im=np.zeros((hp,wp,4),F32); r=np.random.default_rng(6); esc=[(0,96),(110,88),(200,78),(290,68),(370,58),(450,47),(520,37),(585,27),(640,17),(700,9),(760,6),(800,4)]
    for y in range(hp):
        m=(hp-y)/2; w=[b for a,b in esc if m>=a][-1]; x0,x1=int(wp/2-w),int(wp/2+w)+1; q=(np.arange(x0,x1)-wp/2)/w; im[y,x0:x1,:3]=C3(.46,.40,.34)*(.22+.8*np.clip(q*.7+.4,0,1))[:,None]*(.75 if int(m)%16<3 else 1); im[y,x0:x1,3]=1
    G['tw']=im; return im
def e6(t,d,T): # vuelve a caer: el último fotograma enlaza con el primero
    f=max(0,d-t-.04); q=float(np.clip(f/1.55,0,1)); ym=YH+4-1500*q**1.25; im=playa(-f*.35,ym,cal=1.); k=7*(1-q)**3*float(np.clip(f*6,0,1)); return cv2.warpAffine(im.astype(F32),np.array([[1,0,k*math.sin(t*71)],[0,1,k*math.cos(t*59)]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE) if k>.2 else im
ES=[e0,e1,e2,e3,e4,e5,e6]
LAB=[('TAMAÑO REAL · A ESCALA',0),('TAMAÑO REAL · A ESCALA',0),('TAMAÑO REAL · A ESCALA',0),('ESTIMACIÓN · TIEMPO REAL',0),('SIMULACIÓN',1),('ESTIMACIÓN · A ESCALA',0),('SIMULACIÓN',1)]
def capa(t,T):
    i=scene(t,T); a,b=T['cuts'][i],T['cuts'][i+1]; u=t-a; e=T['ev']; L=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(L)
    tx=lambda p,s,z,c='white',an='lm',we=900,sw=7,al=255:d.text(p,s,font=font(int(z),we),fill=tuple(c)+(al,) if not isinstance(c,str) else (255,255,255,al),anchor=an,stroke_width=sw,stroke_fill=(0,0,0,int(225*al/255)))
    lab,q=LAB[i]; f=font(30,700); ww=d.textlength(lab,font=f); x=(W-ww)/2; d.rounded_rectangle((x-52,91,x+ww+26,145),27,fill=(10,16,28,205)); d.ellipse((x-32,109,x-14,127),fill=[(70,220,120),(80,170,255)][q]); d.text((x,118),lab,font=f,fill='white',anchor='lm')
    pop=lambda t0:1+.35*(1-float(ss(0,.18,t-t0)))
    if i==1:
        x=925; k=float(ss(.05,.6,u)); y1=YH-10*KM*k; d.line((x,YH,x,y1),fill=AM+(255,),width=8); [d.line((x-20,yy,x+20,yy),fill=AM+(255,),width=8) for yy in(YH,y1)]
        if t>=e['diez']-.1: tx((1040,y1-62),'10 km',96*pop(e['diez']-.1),AM,'rm',900,10)
        k=int(255*float(ss(1.75,2.1,u)))
        if k>5: tx((250,YH-8.85*KM-76),'EVEREST',50,'white','mm',900,7,k); tx((250,YH-8.85*KM-28),'8,8 km',40,(225,230,240),'mm',700,6,k)
    if i==2:
        cx,cy,z=camara2(u,b-a); Yk=lambda km:H/2+z*(YH-km*KM-cy); k=float(ss(0,.4,t-e['aviones']+.9))
        if k>0:
            yy=Yk(10.3); w=int(W*k); [d.line((xx,yy,xx+22,yy),fill=(255,255,255,235),width=5) for xx in range(0,w,40)]
            px=70+(u*34); s=1.25; P=[(0,0),(10,-7),(60,-9),(122,-8),(146,-36),(160,-36),(151,-6),(158,-2),(150,3),(100,6),(92,6),(118,34),(106,34),(66,7),(20,6)]; d.polygon([(px+(160-x_)*s,yy-46+y_*s) for x_,y_ in P],fill=(255,255,255,255),outline=(0,0,0,255)); tx((60,yy+44),'aviones · 10 km',44,'white','lm',800,7)
    if i==3:
        s=float(np.clip(t3(u,T),0,5.75)); yl=Y0-100*S3; [d.line((xx,yl,xx+22,yl),fill=(255,255,255,200),width=4) for xx in range(0,W,40)]; tx((1040,yl-34),'borde del espacio · 100 km',34,(225,230,240),'rm',700,6)
        tx((1040,700),f'{s:.1f}'.replace('.',',')+' s',120,AM,'rm',900,10)
    if i==5:
        x=1000; k=float(ss(-.1,.95,u)); y1=B5-1500*S5*k; 
        if t>=e['kilometro']-.1: tx((560,y1-90 if y1>420 else 330),'1.500 m',100*pop(e['kilometro']-.1),AM,'mm',900,10)
        k=int(255*float(ss(-.2,.15,t-e['doble'])))
        if k>5: tx((215,B5-828*S5-74),'828 m',54,'white','mm',900,7,k); tx((215,B5-828*S5-30),'el edificio más alto',28,(225,230,240),'mm',700,5,k)
    for cp in T['caps']:
        if cp['a']<=t<cp['b']:
            ws=cp['w']; sz=80; full=' '.join(x[0] for x in ws)
            while d.textlength(full,font=font(sz))>900: sz-=4
            f=font(int(sz*(1+.10*(1-float(ss(0,.10,t-cp['a'])))))); x=(W-d.textlength(full,font=f))/2
            for wd,wa,wb in ws: d.text((x,1400 if i in(3,5) else 1205),wd,font=f,fill=AM if wa<=t<wb else 'white',anchor='lm',stroke_width=9,stroke_fill=(0,0,0,235)); x+=d.textlength(wd+' ',font=f)
    return np.asarray(L).astype(F32)/255
def frame(t,T):
    i=scene(t,T); a,b=T['cuts'][i],T['cuts'][i+1]; im=np.clip(ES[i](t-a,b-a,T),0,1); L=capa(t,T); al=L[...,3:4]; im=im*(1-al)+L[...,2::-1]*al
    if i in(3,5): k=max(0,1-(t-a)/.13)*.3; im=im*(1-k)+k
    n=np.random.default_rng(int(t*1000)).standard_normal((H//2,W//2)).astype(F32); im=im+cv2.resize(n,(W,H))[...,None]*.008
    return (np.clip(im,0,1)*255+.5).astype(np.uint8)
def part(a):
    f0,f1,T,out=a; init(); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
    for f in range(f0,f1): p.stdin.write(frame(f/FPS,T).tobytes())
    p.stdin.close(); p.wait(); return out
if __name__=='__main__':
    T=json.load(open(sys.argv[1])); roca()
    if sys.argv[2]=='--still':
        init(); fr=[cv2.resize(frame(float(x),T),(432,768),interpolation=cv2.INTER_AREA) for x in sys.argv[3:]]
        while len(fr)%5: fr.append(np.zeros_like(fr[0]))
        cv2.imwrite(A2+'still.jpg',np.vstack([np.hstack(fr[i:i+5]) for i in range(0,len(fr),5)]))
    else:
        n=int(T['cuts'][-1]*FPS); e=[n*i//12 for i in range(13)]
        fs=Pool(4,maxtasksperchild=1).map(part,[(e[i],e[i+1],T,f'{A2}part{i:02d}.mp4') for i in range(12)],chunksize=1)
        open(A2+'parts.txt','w').write(''.join(f"file '{f}'\n" for f in fs))
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',A2+'parts.txt','-i',A2+'mix.wav','-c:v','copy','-af','volume=2dB','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',sys.argv[2]],check=True)
