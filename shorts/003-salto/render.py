"""Short 3: el mismo salto en cada mundo. Suelo trazado por rayos, cuerpo celeste y salto a tiempo real (Fobos, acelerado)."""
import sys,json,subprocess,os; AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(AQUI,'../../motor'))
from render import *
A2=AQUI+'/assets/'; FO=1200.; V0=math.sqrt(2*9.81*.45); DP=6.5; PX=FO/DP; TORRE=828.; DT=450.
WD={'tierra':dict(g=9.81,R=6371e3,yh=960,suelo=(.30,.36,.42),n='TIERRA',m='45 cm'),
    'marte':dict(g=3.71,R=3389e3,yh=960,suelo=(.20,.36,.66),n='MARTE',m='1,20 m'),
    'luna':dict(g=1.62,R=1737e3,yh=960,suelo=(.56,.58,.60),n='LUNA',m='2,70 m'),
    'jupiter':dict(g=24.79,R=6e7,yh=960,suelo=(.42,.58,.74),n='JÚPITER',m='18 cm'),
    'fobos':dict(g=.0057,R=11080.,yh=900,suelo=(.36,.40,.45),n='FOBOS',m='800 m')}
def fobos_h(): # altura a lo largo del salto, con la gravedad real que baja al subir
    R=11080.; mu=.0057*R*R; r=R; v=V0; o=[0.]
    while True:
        v-=mu/r/r*.5; r+=v*.5
        if r<R: break
        o.append(r-R)
    return np.array(o)
FH=fobos_h()
def hf(u): return float(np.interp(np.clip(u,0,1),np.linspace(0,1,len(FH)),FH))
def init():
    G['stars']=cv2.resize(rd('ns.jpg'),(3840,1920)); G['earth']=rd('e_earth_atmos_2048.jpg'); G['moon']=moon_disc()
    c=cv2.imread(A+'e_earth_clouds_1024.png',-1).astype(F32)[...,3]/255; G['cl']=(np.clip(cv2.resize(c,(2048,1024))-.12,0,1)**1.15)[...,None]
    m_=rd('p_mars.jpg'); m_[...,0]=np.minimum(m_[...,0],m_[...,1]*.80); m_[...,1]=np.minimum(m_[...,1],m_[...,2]*.80); G['mars']=m_; G['jup']=rd('p_jupiter.jpg')
    N=1536; r=np.random.default_rng(2); T=[]
    for k,q in enumerate((.55,1.,1.)):
        h=craters(N,11+k)*q
        for s,a in((1.1,.5),(3,1.5),(9,4),(30,10)): h+=gaussian_filter(r.standard_normal((N,N)).astype(F32),s,mode='wrap')*a*s*.30
        gy,gx=np.gradient(h); T.append(np.clip(1-(gx*.8+gy*.35)*.55,.25,1.8).astype(F32))
    G['tile']=T; T=[]
    for k in range(3):
        h=np.zeros((N,N),F32)
        for s,a in((1.1,.7),(3,1.6),(9,3.5),(30,9)): h+=gaussian_filter(r.standard_normal((N,N)).astype(F32),s,mode='wrap')*a*s*.34
        gy,gx=np.gradient(h); T.append(np.clip(1-(gx*.8+gy*.35)*.55,.25,1.8).astype(F32))
    G['llano']=T
    G['fig']={}; G['torre']=torre()
    x=np.arange(W); G['cerro']={}
    for k,(s,a) in {'marte':(60,46),'luna':(85,60)}.items():
        n=gaussian_filter(r.standard_normal(W*2),s)*s**.5*1.9+gaussian_filter(r.standard_normal(W*2),9)*.35; G['cerro'][k]=np.clip(n[500:500+W]*a*.55+a*.55,3,190)
def torre():
    # torre escalonada de 828 m, 2 px por metro
    hp,wp=1656,260; im=np.zeros((hp,wp,3),F32); al=np.zeros((hp,wp),F32); r=np.random.default_rng(6)
    esc=[(0,96),(110,88),(200,78),(290,68),(370,58),(450,47),(520,37),(585,27),(640,17),(700,9),(760,5),(800,2.5)]
    for y in range(hp):
        m=(hp-y)/2; w=[b for a,b in esc if m>=a][-1]; x0,x1=int(wp/2-w),int(wp/2+w)+1; u=(np.arange(x0,x1)-wp/2)/w
        im[y,x0:x1]=(np.array([.42,.36,.30],F32)*(.20+.75*np.clip(-u*.8+.35,0,1))[:,None]); al[y,x0:x1]=1
    for m in range(6,620,4):
        w=[b for a,b in esc if m>=a][-1]
        for x in range(int(-w+4),int(w-4),7):
            if r.random()<.42: y=hp-m*2; xx=int(wp/2+x); im[y-3:y+1,xx:xx+4]=np.array([.35,.72,1.],F32)*r.uniform(.45,1.1)
        if m%60<4: im[hp-m*2-2:hp-m*2+1]*=.4
    return np.dstack([im,al[...,None]])
# ---------- astronauta: cápsulas con volumen
def figura(pose,giro=0.,S=1.):
    """pose: ángulos (grados). Devuelve imagen, alfa. 185 px por metro a S=1; origen (300,560) = pies de pie."""
    k=(tuple(round(p) for p in pose),round(giro),S)
    if k in G['fig']: return G['fig'][k]
    n=620; Y,X=np.mgrid[0:n,0:n].astype(F32); s=PX*S; zb=np.full((n,n),-1e9,F32); col=np.zeros((n,n,3),F32); al=np.zeros((n,n),F32)
    agacha,brI,brD,plI,plD,coI,coD=pose
    L=np.array([-.62,-.55,.56])
    def cap(p,q,ra,rb,c,z0=0.):
        p=np.array(p,float);q=np.array(q,float); d=q-p; ll=max((d*d).sum(),1e-6); u=np.clip(((X-p[0])*d[0]+(Y-p[1])*d[1])/ll,0,1); rr=ra+(rb-ra)*u
        dx,dy=X-(p[0]+u*d[0]),Y-(p[1]+u*d[1]); r2=(dx*dx+dy*dy)/(rr*rr); z=np.sqrt(np.clip(1-r2,0,1)); Z=z*rr+z0
        a=np.clip((1-np.sqrt(r2))*rr/1.4+.5,0,1); m=(a>0)&(Z>zb)
        li=np.clip(dx/rr*L[0]+dy/rr*L[1]+z*L[2],0,1); rim=(1-z)**3*.35*np.clip(dx/rr*.8+.5,0,1)
        cc=np.array(c,F32)*(.13+.95*li)[...,None]+rim[...,None]*G.get('rim',np.array([.5,.4,.35],F32))
        o=col[m]; k_=a[m][:,None]; col[m]=o*(1-k_)*(al[m][:,None]>0)+cc[m]*np.where(al[m][:,None]>0,k_,1); al[m]=np.maximum(al[m],a[m]); zb[m]=np.where(a[m]>.6,Z[m],zb[m])
    BL,GR,NA,DO=(.90,.92,.93),(.50,.48,.46),(.10,.42,.95),(.10,.45,.85)
    x0,fy=300.,560.; pie=lambda a:math.radians(a); mu,pa,to=.44*s,.42*s,.52*s
    alt=fy-.10*s-(mu+pa)*math.cos(pie(agacha*.5)) if agacha else fy-.10*s-mu-pa
    cad=np.array([x0,alt]); hom=cad+[0,-to]
    def pierna(sg,ang,cod):
        c=cad+[sg*.11*s,0]; r=c+mu*np.array([math.sin(pie(ang)),math.cos(pie(ang))]); t=r+pa*np.array([math.sin(pie(ang-cod)),math.cos(pie(ang-cod))])
        cap(c,r,.115*s,.10*s,BL,sg*3); cap(r,t,.10*s,.092*s,BL,sg*3); cap(r+[0,-2],r+[0,3],.108*s,.108*s,GR,sg*3+2); cap(t,t+[sg*.03*s+.05*s,.045*s],.095*s,.07*s,GR,sg*3+2)
    def brazo(sg,ang,cod):
        c=hom+[sg*.235*s,.05*s]; r=c+.29*s*np.array([sg*math.sin(pie(ang)),math.cos(pie(ang))]); t=r+.27*s*np.array([sg*math.sin(pie(ang+cod)),math.cos(pie(ang+cod))])
        cap(c,r,.088*s,.078*s,BL,8); cap(r,t,.078*s,.066*s,BL,9); cap(c+(r-c)*.45,c+(r-c)*.62,.090*s,.088*s,NA,9); cap(t,t+(t-r)*.22,.066*s,.06*s,GR,10)
    cap(hom+[-.13*s,.02*s],cad+[-.13*s,-.12*s],.17*s,.16*s,GR,-30); cap(hom+[.13*s,.02*s],cad+[.13*s,-.12*s],.17*s,.16*s,GR,-30)
    pierna(-1,plI,coI); pierna(1,plD,coD)
    cap(hom+[0,.06*s],cad,.215*s,.175*s,BL,0); cap(hom+[-.07*s,.2*s],hom+[.07*s,.2*s],.07*s,.07*s,GR,.17*s); cap(hom+[.05*s,.2*s],hom+[.055*s,.2*s],.018*s,.018*s,NA,.27*s)
    brazo(-1,brI,28); brazo(1,brD,28)
    cb=hom+[0,-.17*s]; cap(cb,cb+[0,.01],.175*s,.175*s,BL,10)
    # visera
    vx,vy,rx,ry=cb[0]+.015*s,cb[1]+.005*s,.138*s,.115*s; r2=((X-vx)/rx)**2+((Y-vy)/ry)**2; a=np.clip((1-np.sqrt(r2))*rx/1.4+.5,0,1)[...,None]
    v=np.clip(.25+.6*(1-(Y-vy)/ry*.5-.5),0,1)[...,None]*np.array([.12,.40,.72],F32)*.85+np.exp(-(((X-vx+.05*s)/(.035*s))**2+((Y-vy+.045*s)/(.022*s))**2))[...,None]*.95
    col=col*(1-a)+v*a
    if giro: M=cv2.getRotationMatrix2D((x0,float(cad[1])),giro,1); col=cv2.warpAffine(col*al[...,None],M,(n,n)); al=cv2.warpAffine(al,M,(n,n)); col=col/np.maximum(al,1e-3)[...,None]
    if len(G['fig'])>60: G['fig'].clear()
    G['fig'][k]=(col,al[...,None]); return G['fig'][k]
def pose(u,vuelo=False,t=0.):
    # u<0 preparando; 0..1 en el aire; >1 al caer
    if vuelo: a=math.sin(t*1.7); return (0,128+14*a,120-12*a,-10+12*a,12-10*a,-18-8*a,-30+10*a)
    q=lambda a,b,k:tuple(x+(y-x)*k for x,y in zip(a,b))
    pie_,ag,ar,al_=(0,14,14,-3,3,0,0),(62,-40,-40,-26,26,-52,52),(0,150,150,-4,4,0,0),(0,105,105,-16,18,-34,-30)
    if u<0: return q(pie_,ag,float(ss(-1,-.35,u))) if u<-.35 else q(ag,ar,float(ss(-.35,0,u)))
    if u<=1: return q(ar,al_,float(ss(0,.45,u))) if u<.55 else q(al_,(0,60,60,-8,8,-8,-6),float(ss(.55,1,u)))
    return q((40,40,40,-18,18,-36,36),pie_,float(ss(1,1.9,u)))
def suelo(im,w,hc,base):
    R,yh=w['R'],w['yh']; dip=math.acos(R/(R+hc)); y0=int(max(yh+FO*math.tan(dip)-2,0))
    if y0>=H: return im
    y,x=np.mgrid[y0:H,0:W].astype(np.float64); dx,dy,dz=x-540,yh-y,FO; n=np.sqrt(dx*dx+dy*dy+dz*dz); dyn=dy/n
    b=(R+hc)*dyn; c=hc*(2*R+hc); D=b*b-c; ok=(D>0)&(b<0); t=np.where(ok,c/np.maximum(-b+np.sqrt(np.clip(D,0,None)),1e-9),1e7)
    X,Z=t*dx/n,t*dz/n; X=np.arcsin(np.clip(X/(R+0.),-1,1))*R; pie=t*t/(FO*np.maximum(hc,.3))+t/FO; v=np.ones(t.shape,F32); N=1536
    for T_,L_,p in zip(G['llano' if base=='tierra' else 'tile'],(9.,170.,3600.),(.75,.9,1.)):
        tx=L_/N; k=np.clip(1.6-pie/tx*.33,0,1).astype(F32)*p; mx=np.abs(((X/tx+500)%(2*N))-N).astype(F32); my=np.abs(((Z/tx+300)%(2*N))-N).astype(F32)
        v*=1+k*(cv2.remap(T_,np.minimum(mx,N-1.),np.minimum(my,N-1.),cv2.INTER_LINEAR)-1)
    g=v[...,None]*np.array(w['suelo'],F32)
    if base=='jupiter':
        q=cv2.remap(G['jup'],(((X*9+900)%2000)*.5+20).astype(F32),(np.abs(((Z*5+300)%800)-400)+280).astype(F32),cv2.INTER_LINEAR); g=q*(.55+.35*v[...,None])*.9
    hz={'tierra':((.30,.42,.80),260.),'marte':((.42,.60,.82),420.),'jupiter':((.50,.66,.82),90.)}.get(base)
    if hz: f=(1-np.exp(-t/hz[1]))[...,None].astype(F32); g=g*(1-f)+np.array(hz[0],F32)*f
    a=np.clip((y-(yh+FO*math.tan(dip)))+.5,0,1)[...,None].astype(F32)*ok[...,None]
    # sombra del astronauta
    G['sombra']=(X,Z,y0); im[y0:]=im[y0:]*(1-a)+g*a; return im
def cielo(b,t):
    y,x=np.mgrid[0:H,0:W].astype(F32); u=(y/960)[...,None]
    if b=='tierra':
        im=np.array([.42,.22,.12],F32)*(1-u)+np.array([.38,.50,.92],F32)*u; im=im+np.exp(-(((x-250)/330)**2+((y-930)/210)**2))[...,None]*np.array([.12,.38,.55],F32)
        r=np.random.default_rng(9); X=-20
        while X<W:
            w=int(r.integers(28,74)); h=int(r.integers(40,210)*(1.25 if 600<X<1000 else .7)); im[960-h:962,max(X,0):X+w]=np.array([.30,.24,.28],F32)
            for yy in range(960-h+8,955,11):
                for xx in range(max(X,0)+5,min(X+w-5,W-4),9):
                    if r.random()<.28: im[yy:yy+4,xx:xx+4]=np.array([.40,.75,1.],F32)
            X+=w+int(r.integers(-4,12))
        return im
    if b=='marte':
        im=np.array([.22,.36,.56],F32)*(1-u)+np.array([.44,.62,.84],F32)*u; d=np.hypot(x-250,y-430)[...,None]; im=im+np.exp(-d/150)*np.array([.34,.24,.12],F32)+np.clip((15-d)/2,0,1)*np.array([.6,.5,.4],F32); c=(.24,.37,.60)
    elif b=='jupiter':
        q=cv2.resize(G['jup'][300:560,200:460],(W,1000),interpolation=cv2.INTER_CUBIC); q=cv2.GaussianBlur(q,(0,0),7); im=np.zeros((H,W,3),F32); im[:1000]=q*.92; k=np.clip((y-520)/440,0,1)[...,None]; return im*(1-k)+np.array([.50,.66,.82],F32)*k
    else:
        im=G['stars'][:,700:700+W]*(.85 if b=='luna' else .6); im=im.copy()
        if b=='luna': s,a=sphere(G['earth'],44,1.2,.35,np.array([-.75,-.25,.6]),G['cl']); paste(im,s*1.15,a,240,420); c=(.30,.31,.32)
        else: return im
    hc=G['cerro'][b]; m=np.clip(y-(960-hc[None,:]),0,1)[...,None]; gr=np.gradient(gaussian_filter(hc,3)); sh=np.clip(.72+gr*.9,.15,1.35)[None,:,None]; return im*(1-m)+np.array(c,F32)*sh*m
def pega_fig(im,ps,x,yp,giro=0.,S=1.):
    c,a=figura(ps,giro,S); y0=int(round(yp-560)); x0=int(x-300); Y0,Y1,X0,X1=max(y0,0),min(y0+620,H),max(x0,0),min(x0+620,W)
    if Y1<=Y0 or X1<=X0: return
    k=(slice(Y0-y0,Y1-y0),slice(X0-x0,X1-x0)); im[Y0:Y1,X0:X1]=im[Y0:Y1,X0:X1]*(1-a[k])+c[k]*a[k]
def saltos(b,t,T): # (u, altura en m)
    e=T['ev']; g=WD[b]['g']; d=2*V0/g; ini={'tierra':[e['tierra']+.55,e['tierra']+2.0],'marte':[e['marte']-.35],'luna':[e['luna']+.05],'jupiter':[e['jupiter']+1.3,e['jupiter']+2.35,e['jupiter']+3.4]}[b]
    u=-1.; h=0.
    for s in ini:
        if t>=s-.5: u=(t-s)/.5 if t<s else (t-s)/d if t<s+d else 1+(t-s-d)/.45*.9
        if s<=t<=s+d: q=t-s; h=V0*q-g*q*q/2
    if u>1.9: u=-1.
    return u,h
def fobos(t,T):
    e=T['ev']; F=T['cuts'][-1]; s0=e['salto']; s1=e['nocrees']+.15
    if t<T['cuts'][1]: u=.115+(t/T['cuts'][1])**.8*.36            # gancho: ya va subiendo
    elif t<s0: return -1+max(0,(t-s0+.5)/.5),0.,0.
    elif t<s1: u=(t-s0)/(s1-s0)
    elif t<s1+.5: return 1+(t-s1)*.8,0.,1.
    else: u=.115*float(np.clip((t-s1-.5)/(F-s1-.5),0,1))**1.0        # vuelve a subir y enlaza con el principio
    return u,hf(u),u
def mundo(t,T):
    i=scene(t,T); return ('fobos','tierra','marte','luna','jupiter','fobos')[i]
def imagen(t,T):
    b=mundo(t,T); w=WD[b]
    if b!='fobos':
        G['rim']=np.array({'tierra':(.35,.45,.8),'marte':(.25,.42,.7),'luna':(.45,.42,.40),'jupiter':(.4,.55,.7)}[b],F32)
        k=('fondo',b)
        if k not in G:
            for q in [q for q in G if isinstance(q,tuple)]: G.pop(q)
            G['fig'].clear(); im=suelo(cielo(b,t).astype(F32),w,1.2,b); G[k]=(im,G['sombra'])
        im,(X,Z,y0)=G[k]; im=im.copy(); u,h=saltos(b,t,T)
        r=.42+.10*h; s=np.exp(-(((X+.08)/r)**2+((Z-DP-.02)/(r*.8))**2))*.78/(1+h*.8); im[y0:]*=(1-s)[...,None].astype(F32)
        pega_fig(im,pose(u),540-.0*PX,w['yh']+1.2*PX-h*PX); return vign(im,.3)
    u,h,_=fobos(t,T); G['rim']=np.array([.25,.40,.75],F32); G['fig'].clear() if len(G['fig'])>50 else 0
    hc=1.2+h; im=cielo('fobos',t); s,a=G.setdefault('marteS',sphere(G['mars'],465,3.6,.1,np.array([-.70,-.30,.65]))); paste(im,s*.95,a,600,430)
    im=suelo(im.astype(F32),w,hc,'fobos'); X,Z,y0=G['sombra'] if h<400 else (None,)*3
    esc=FO/DT/2; tw=cv2.resize(G['torre'],None,fx=esc,fy=esc,interpolation=cv2.INTER_AREA if esc<1 else cv2.INTER_LINEAR); yb=w['yh']+FO/DT*(hc+DT*DT/2/w['R']); th=tw.shape[0]; paste2(im,tw,235,yb-th)
    if X is not None and h<60: r=.42+.02*h; q=np.exp(-(((X-.55)/r)**2+((Z-DP)/(r*.8))**2))*.78/(1+h*.12); im[y0:]*=(1-q)[...,None].astype(F32)
    v=float(ss(0,14,h)); ps=pose(max(u,0) if h>0 else (u if u<0 else u),False) if v<.02 else pose(0,True,t); 
    if h>0 and v<1: a0=pose(0); b0=pose(0,True,t); ps=tuple(p+(q-p)*v for p,q in zip(a0,b0))
    yp=w['yh']+1.2*PX-30*v; pega_fig(im,ps,540+.55*PX,yp,v*(14*math.sin(t*.8)+4)); return vign(im,.25)
def paste2(im,s,cx,y):
    n,m=s.shape[:2]; x0,y0=int(cx-m/2),int(round(y)); Y0,Y1=max(y0,0),min(y0+n,H)
    if Y1<=Y0: return
    X0,X1=max(x0,0),min(x0+m,W); k=(slice(Y0-y0,Y1-y0),slice(X0-x0,X1-x0)); a=s[k][...,3:4]; im[Y0:Y1,X0:X1]=im[Y0:Y1,X0:X1]*(1-a)+s[k][...,:3]*a
AM=(255,210,50)
def capa(t,T):
    b=mundo(t,T); w=WD[b]; e=T['ev']; i=scene(t,T); a=T['cuts'][i]; L=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(L)
    tx=lambda p,s,z,c='white',an='lm',we=900,sw=7:d.text(p,s,font=font(int(z),we),fill=c,anchor=an,stroke_width=sw,stroke_fill=(0,0,0,225))
    lab='CÁLCULO REAL · CÁMARA RÁPIDA' if b=='fobos' else 'CÁLCULO REAL · VELOCIDAD REAL'; f=font(30,700); ww=d.textlength(lab,font=f); x=(W-ww)/2
    d.rounded_rectangle((x-52,91,x+ww+26,145),27,fill=(10,16,28,205)); d.ellipse((x-32,109,x-14,127),fill=(70,220,120)); d.text((x,118),lab,font=f,fill='white',anchor='lm')
    if b!='fobos':
        k=1+.3*(1-float(ss(0,.18,t-a))); tx((540,225),w['n'],92*k,'white','mm',900,9)
        u,h=saltos(b,t,T); hm=V0*V0/2/w['g']; y0=w['yh']+1.2*PX; x=800; top=y0-3.0*PX
        d.line((x,y0,x,top),fill=(255,255,255,170),width=4)
        for q in range(0,7): yy=y0-q*.5*PX; d.line((x,yy,x+(34 if q%2==0 else 18),yy),fill=(255,255,255,200),width=4); q%2==0 and q and tx((x+46,yy),f'{q//2} m',34,(225,230,240),'lm',700,5)
        G.setdefault('mx',{}); vis=t>={'tierra':e['cm'],'marte':e['metro']-.15,'luna':e['dosm'],'jupiter':e['menos']}[b]
        if u>=0 and h>0: d.line((x,y0,x,y0-h*PX),fill=AM+(255,),width=12)
        if vis: yy=y0-hm*PX; d.line((560,yy,x+20,yy),fill=AM+(255,),width=6); kk=1+.35*(1-float(ss(0,.18,t-{'tierra':e['cm'],'marte':e['metro']-.15,'luna':e['dosm'],'jupiter':e['menos']}[b]))); tx((262,790 if b=='luna' else 545),w['m'],112*kk,AM,'mm',900,10)
    else:
        u,h,_=fobos(t,T); hc=1.2+h; yt=w['yh']-FO/DT*(TORRE-hc-DT*DT/2/w['R'])
        if i==0 or t>e['salto']-.05:
            if h>0: tx((985,600),f'{int(round(h/5)*5)} m',100,AM,'rm',900,10)
            if t>=e['salto'] and t<e['nocrees']: tx((985,680),f'minuto {int(round(u*19))}',44,'white','rm',800,6)
        else: k=1+.3*(1-float(ss(0,.18,t-e['fobos']))); t>=e['fobos'] and (tx((540,225),'FOBOS',92*k,'white','mm',900,9),t>e['fobos']+.7 and tx((540,300),'luna de Marte',44,(225,230,240),'mm',700,6))
        if 250<yt<1200: tx((235,yt-62),'828 m',46,'white','mm',900,6); tx((235,yt-24),'el edificio más alto',28,(225,230,240),'mm',700,5)
    for cp in T['caps']:
        if cp['a']<=t<cp['b']:
            ws=cp['w']; sz=80; full=' '.join(x[0] for x in ws)
            while d.textlength(full,font=font(sz))>900: sz-=4
            f=font(int(sz*(1+.10*(1-float(ss(0,.10,t-cp['a'])))))); x=(W-d.textlength(full,font=f))/2
            for wd,wa,wb in ws: d.text((x,1400),wd,font=f,fill=AM if wa<=t<wb else 'white',anchor='lm',stroke_width=9,stroke_fill=(0,0,0,235)); x+=d.textlength(wd+' ',font=f)
    return np.asarray(L).astype(F32)/255
def frame(t,T):
    im=np.clip(imagen(t,T),0,1); L=capa(t,T); al=L[...,3:4]; im=im*(1-al)+L[...,2::-1]*al; a=T['cuts'][scene(t,T)]
    if a>0: k=max(0,1-(t-a)/.13)*.30; im=im*(1-k)+k
    n=np.random.default_rng(int(t*1000)).standard_normal((H//2,W//2)).astype(F32); im=im+cv2.resize(n,(W,H))[...,None]*.007
    return (np.clip(im,0,1)*255+.5).astype(np.uint8)
def part(a):
    f0,f1,T,out=a; init(); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
    for f in range(f0,f1): p.stdin.write(frame(f/FPS,T).tobytes())
    p.stdin.close(); p.wait(); return out
if __name__=='__main__':
    T=json.load(open(sys.argv[1]))
    if sys.argv[2]=='--still':
        init(); fr=[cv2.resize(frame(float(x),T),(432,768),interpolation=cv2.INTER_AREA) for x in sys.argv[3:]]
        while len(fr)%5: fr.append(np.zeros_like(fr[0]))
        cv2.imwrite(A2+'still.jpg',np.vstack([np.hstack(fr[i:i+5]) for i in range(0,len(fr),5)]))
    else:
        n=int(T['cuts'][-1]*FPS); e=[n*i//12 for i in range(13)]
        fs=Pool(4,maxtasksperchild=1).map(part,[(e[i],e[i+1],T,f'{A2}part{i:02d}.mp4') for i in range(12)],chunksize=1)
        open(A2+'parts.txt','w').write(''.join(f"file '{f}'\n" for f in fs))
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',A2+'parts.txt','-i',A2+'mix.wav','-c:v','copy','-af','volume=2dB','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',sys.argv[2]],check=True)
