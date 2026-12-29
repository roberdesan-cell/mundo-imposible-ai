"""Render del Short 'La Luna a 400 km'. Uso: render.py T.json salida.mp4 | render.py T.json --still t1 t2..."""
import cv2,numpy as np,json,sys,subprocess,math,os
from multiprocessing import Pool
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter,map_coordinates
cv2.setNumThreads(1)
A=os.path.join(os.path.dirname(os.path.abspath(__file__)),'assets/')
W,H,FPS=1080,1920,30
F32=np.float32
def rd(f): return cv2.imread(A+f).astype(F32)/255
def ss(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
# ---------- Luna vista desde 400 km (perspectiva real sobre foto de la NASA)
def craters(n,seed=3):
    r=np.random.default_rng(seed); h=np.zeros((n,n),F32)
    for _ in range(9000):
        R=min(2.2*(r.random()**(-1/1.7)),n*.010); x,y=r.random(2)*n; m=int(R*2.2)+2
        x0,x1,y0,y1=int(max(x-m,0)),int(min(x+m,n)),int(max(y-m,0)),int(min(y+m,n))
        if x1-x0<2 or y1-y0<2: continue
        Y,X=np.mgrid[y0:y1,x0:x1]; d=np.hypot(X-x,Y-y)/R
        h[y0:y1,x0:x1]+=(np.where(d<1,(d*d-1)*.8,0)+.35*np.exp(-((d-1)/.22)**2)).astype(F32)*R*.20
    return h
def moon_disc(N=2000):
    f=A+'moon_disc.npy'
    if os.path.exists(f): return np.load(f)
    im=rd('nm.jpg'); g=im.max(2)>.12
    ys,xs=np.where(g); cx,cy=(np.percentile(xs,.05)+np.percentile(xs,99.95))/2,(np.percentile(ys,.05)+np.percentile(ys,99.95))/2; R0=(np.percentile(xs,99.95)-np.percentile(xs,.05))/2
    y,x=np.mgrid[0:N,0:N].astype(F32); u=(x-N/2)/(N/2-4); v=(y-N/2)/(N/2-4); rho=np.hypot(u,v)
    D=2137.4/1737.4; al=np.arctan(rho*math.tan(math.asin(1/D)))
    ga=np.arcsin(np.clip(D*np.sin(al),0,1))-al; k=np.sin(ga)/np.maximum(rho,1e-6)
    ox,oy=-.10,.05   # algo descentrado: mares y tierras altas
    tex=cv2.remap(im,(cx+(u*k+ox)*R0).astype(F32),(cy+(v*k+oy)*R0).astype(F32),cv2.INTER_CUBIC)
    grey=tex.mean(2,keepdims=True); tex=grey*.75+tex*.25
    lo=gaussian_filter(tex[...,0],60); tex=np.clip((tex-.47)*2.0+.43,0.03,1.2)
    h=craters(N)+gaussian_filter(grey[...,0],1.6)*9
    n1=np.random.default_rng(1)
    for s,a in((1.2,.9),(3,2),(9,5)): h+=gaussian_filter(n1.standard_normal((N,N)).astype(F32),s)*a*s*.35
    gy,gx=np.gradient(h); rel=np.clip(1-(gx*.75+gy*.45)*.62,.25,1.9)
    nx,ny=np.sin(ga)*u/np.maximum(rho,1e-6),np.sin(ga)*v/np.maximum(rho,1e-6)
    L=np.clip(.66-1.25*nx*.95-1.0*ny*.6,0,1.35)**1.1    # terminador suave
    col=tex*(rel*L)[...,None]*np.array([.94,.99,1.04],F32)*1.12
    a=np.clip((1-rho)*(N/2-4)/1.5,0,1)
    out=np.dstack([col,a,rho]).astype(F32); np.save(f,out); return out
def place(img,cx,cy,R,rot=0):
    n=img.shape[0]; s=2*R/n; M=cv2.getRotationMatrix2D((n/2,n/2),rot,s); M[0,2]+=cx-n/2; M[1,2]+=cy-n/2
    return cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_AREA if s<.6 else cv2.INTER_LINEAR)
# ---------- fondos
class Clip:
    def __init__(s,f,x0,x1): s.c=cv2.VideoCapture(A+f); s.x=(x0,x1); s.i=-1; s.f=None
    def get(s,i):
        i=int(i)
        if i<s.i or i>s.i+40: s.c.set(1,i); s.i=i-1
        while s.i<i:
            ok,g=s.c.read(); s.i+=1
            if ok: s.f=g
        return cv2.resize(s.f[:,s.x[0]:s.x[1]],(W,H),interpolation=cv2.INTER_CUBIC).astype(F32)/255
def street_mask(im):
    s=cv2.resize(im,(540,960)); g=s.min(2); med=np.median(g[:180,60:480]); m=np.clip((g-(med-.17))/.09,0,1); m[540:]=0
    b=(m>.3).astype(np.uint8); _,l=cv2.connectedComponents(b); t=np.unique(l[:3]); m*=np.isin(l,t[t>0])
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3)))
    return cv2.GaussianBlur(cv2.resize(m,(W,H)),(0,0),1.3)[...,None]
G={}
def init():
    G['moon']=moon_disc(); G['st']=Clip('v3428.mp4',780,1388); G['gd']=Clip('v3130.mp4',600,1208); G['la']=Clip('v4183.mp4',60,668)
    G['stars']=cv2.resize(rd('ns.jpg'),(3840,1920))
    G['earth']=rd('e_earth_atmos_2048.jpg'); c=cv2.imread(A+'e_earth_clouds_1024.png',-1).astype(F32)/255; c=c[...,3] if c.ndim==3 and c.shape[2]==4 else c[...,0]; G['cl']=(np.clip(cv2.resize(c,(2048,1024))-.12,0,1)**1.15)[...,None]
    G['pl']={p:rd(f'p_{p}.jpg') for p in('mercury','venus_atmosphere','mars','jupiter','saturn','uranus','neptune')}
    G['sim']=np.load(A+'sim.npy',mmap_mode='r'); G['pc']=np.random.default_rng(5).uniform(.45,1.05,G['sim'].shape[1]).astype(F32)
def vign(im,k=.35):
    if 'v' not in G:
        y,x=np.mgrid[0:H,0:W]; G['v']=(((x/W-.5)**2+(y/H-.5)**2*.9)*2)[...,None].astype(F32)
    return im*(1-k*G['v'])
def plane(x,y,s=1.0):
    P=[(0,0),(10,-7),(60,-9),(122,-8),(146,-36),(160,-36),(151,-6),(158,-2),(150,3),(100,6),(92,6),(118,34),(106,34),(66,7),(20,6)]
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array([((x+a*s)*16,(y+b*s)*16) for a,b in P],np.int32)],255,cv2.LINE_AA,4); return cv2.GaussianBlur(m,(0,0),.8)[...,None].astype(F32)/255
def small(n): m=G['moon']; return np.dstack([cv2.resize(m[...,:3],(n,n),interpolation=cv2.INTER_AREA),cv2.resize(m[...,3],(n,n),interpolation=cv2.INTER_AREA)])
# S1: calle
def s1(t,d):
    im=G['st'].get(t*20); m=street_mask(im); p=t/d
    R=600+45*p; mo=place(G['moon'],650-25*p,250+50*(1-ss(0,1.0,t)),R)
    sky=im*np.array([.42,.27,.22],F32)*.75
    sky=sky*(1-.45*mo[...,3:4])+mo[...,:3]*mo[...,3:4]*1.02
    pl=plane(1130-250*t,300+10*t); sky=sky*(1-pl)+pl*.02
    hz=np.linspace(0,1,H,dtype=F32)[:,None,None]; sky=sky+np.clip(hz-.12,0,1)*np.array([.26,.22,.24],F32)*.9
    fg=im*np.array([.78,.66,.60],F32)*.72+im**2*.18
    return vign(sky*m+fg*(1-m))
# S2: ancho en el cielo, ciudad de dia
def cityday(t,d,cx,cy,R,dark,sun=None,moonk=1.):
    im=G['gd'].get(30+t*14); y=np.arange(H,dtype=F32)[:,None,None]
    hor=970; m=np.clip((hor-y)/70,0,1)
    mo=place(G['moon'],cx,cy,R); a=mo[...,3:4]
    base=im*np.array([.72,.62,.62],F32)
    sk=base.copy()
    if sun is not None:
        yy,xx=np.mgrid[0:H,0:W].astype(F32); r=np.hypot(xx-sun[0],yy-sun[1])[...,None]
        s=(np.clip((34-r)/4,0,1)*2.2+np.exp(-r/60)*.9+np.exp(-r/260)*.35)*np.array([.75,.92,1.],F32)
        vis=1-dark; sk=sk*(1-.93*dark)+s*vis*(1-a)
        sk=sk+dark*np.array([.17,.085,.045],F32)*(1-a)*(.35+.65*y/hor); sk=sk*(1-a*.86)+mo[...,:3]*a*.085*np.array([1.25,1.,.85],F32)+(np.exp(-((mo[...,4:5]-1)/.012)**2)*(mo[...,4:5]>.5))*np.array([.5,.42,.36],F32)*(.25+.5*dark)
        glow=np.exp(-((y-hor)/150)**2)*np.array([.10,.24,.42],F32)*dark; sk=sk+glow*np.clip(im*2.2,0,1.3)
        gr=im*(1-.86*dark)*np.array([1,.97,.95],F32)
        lum=np.clip((im.max(2,keepdims=True)-.62)*3,0,1); gr=gr+lum*np.array([.25,.55,.8],F32)*dark*.55
    else:
        sk=sk*(1-.35*a)+mo[...,:3]*a*.92; gr=im*np.array([.85,.8,.8],F32)
    return vign(sk*m+gr*(1-m),.3)
def s2(t,d):
    p=ss(0,d,t); im=cityday(t,d,540,470,500+20*p,0)
    return im
def s3(t,d):
    p=t/d; x=-620+2020*p; cx,cy,R=x,430,640; sun=(560,400)
    dist=math.hypot(sun[0]-cx,sun[1]-cy); dark=float(ss(R+70,R-60,dist) if False else 1-ss(R-60,R+70,dist))
    return cityday(t+3,d,cx,cy,R,dark,sun)
# S4: espacio (particulas con orbitas reales)
def sphere(tex,R,lon,tilt,Ld,cl=None,ss_=2):
    n=int(R*2+8); y,x=np.mgrid[0:n,0:n].astype(F32); u=(x-n/2)/R; v=(y-n/2)/R; r2=u*u+v*v
    z=np.sqrt(np.clip(1-r2,0,1)); c,s=math.cos(tilt),math.sin(tilt); Y=-v*c+z*s; Z=v*s+z*c
    th,tw=tex.shape[:2]; la=np.arcsin(np.clip(Y,-1,1)); lo=np.arctan2(u,Z)+lon
    mx=((lo/(2*np.pi))%1*(tw-1)).astype(F32); my=((.5-la/np.pi)*(th-1)).astype(F32)
    c_=cv2.remap(tex,mx,my,cv2.INTER_LINEAR)
    if cl is not None: k=cv2.remap(cl,mx,my,cv2.INTER_LINEAR); k=k[...,None] if k.ndim==2 else k; c_=c_*(1-k*.85)+k*.95
    l=np.clip(u*Ld[0]+v*Ld[1]+z*Ld[2],0,1)
    c_=c_*(l*1.15+.02)[...,None]
    if cl is not None: f=((1-z)**2.6*(l*.9+.05))[...,None]; c_=c_+f*np.array([1.,.62,.28],F32)
    return c_,np.clip((1-np.sqrt(r2))*R/1.3+.5,0,1)[...,None]
def paste(im,s,a,cx,cy):
    n=s.shape[0]; x0,y0=int(cx-n/2),int(cy-n/2); X0,Y0,X1,Y1=max(x0,0),max(y0,0),min(x0+n,W),min(y0+n,H)
    if X1<=X0 or Y1<=Y0: return
    k=(slice(Y0-y0,Y1-y0),slice(X0-x0,X1-x0)); o=im[Y0:Y1,X0:X1]; im[Y0:Y1,X0:X1]=o*(1-a[k])+s[k]*a[k]
LD=np.array([-.62,-.38,.69])
def s4(t,d,split=False):
    im=G['stars'][:,900:900+W]*.55; S=G['sim']; p=t/d
    Re=300-60*ss(.35,1,p); cx,cy=540,800; inc=math.radians(24); roll=math.radians(-13)
    i=min(int(p*(len(S)-1)),len(S)-1); P=np.asarray(S[i])
    x,y=P[:,0],P[:,1]; z=P[:,2]; sx=x; sy=-y*math.sin(inc)-z*math.cos(inc); dep=-y*math.cos(inc)+z*math.sin(inc)
    X=sx*math.cos(roll)-sy*math.sin(roll); Y=sx*math.sin(roll)+sy*math.cos(roll)
    r=np.sqrt((P**2).sum(1)); ok=r>1.0
    # sombra de la Tierra
    # LD en pantalla (x, y abajo, z hacia camara)
    dot=X*LD[0]+Y*LD[1]+dep*LD[2]; per=np.sqrt(np.clip(r*r-dot*dot,0,None)); lit=np.where((dot<0)&(per<1),.06,1.)
    px=cx+X*Re; py=cy+Y*Re; br=G['pc']*lit
    brk=float(ss(.10,.24,p))
    def splat(sel):
        buf=np.zeros((H,W),F32); q=sel&ok&(px>2)&(px<W-3)&(py>2)&(py<H-3)
        a,b=px[q],py[q]; ia,ib=a.astype(int),b.astype(int); fa,fb=a-ia,b-ib; w=br[q]
        for dx,wx in((0,1-fa),(1,fa)):
            for dy,wy in((0,1-fb),(1,fb)): np.add.at(buf,(ib+dy,ia+dx),w*wx*wy)
        buf=buf*.5+cv2.GaussianBlur(buf,(0,0),2.2)*1.5
        return (1-np.exp(-buf*.62))[...,None]*np.array([.80,.88,.95],F32)
    back=(dep<0)
    def moonb():
        if brk>=1: return
        c=P.mean(0) if i<4 else np.median(P,0); q=np.array([c[0],-c[1]*math.sin(inc)]); mx,my=q[0]*math.cos(roll)-q[1]*math.sin(roll),q[0]*math.sin(roll)+q[1]*math.cos(roll)
        R=.273*Re; n=int(2*R); mo=small(n); mc=mo[...,:3]*1.05
        yy,xx=np.mgrid[0:n,0:n]; rng=np.random.default_rng(2); cr=np.zeros((n,n),np.uint8)
        g=ss(.02,.14,p)
        for _ in range(9):
            a=rng.random()*6.28; pt=np.array([n/2+math.cos(a)*n*.5,n/2+math.sin(a)*n*.5]); di=-np.array([math.cos(a),math.sin(a)])
            for k in range(int(16*g)):
                a2=rng.normal(0,.5); dd=np.array([di[0]*math.cos(a2)-di[1]*math.sin(a2),di[0]*math.sin(a2)+di[1]*math.cos(a2)]); q2=pt+dd*n*.045
                cv2.line(cr,tuple(pt.astype(int)),tuple(q2.astype(int)),255,2,cv2.LINE_AA); pt=q2
        cf=(cr/255.).astype(F32)[...,None]; mc=mc*(1-cf*.9)+cv2.GaussianBlur(cf,(0,0),3)[...,None]*np.array([.12,.35,.8],F32)*.9
        paste(im,mc,mo[...,3:4]*(1-brk),cx+mx*Re,cy+my*Re)
    im+=splat(back)*brk
    e,a=sphere(G['earth'],Re,2.2+t*.05,.35,LD,G['cl'])
    n=e.shape[0]; yy,xx=np.mgrid[0:H,0:W].astype(F32); rr=np.hypot(xx-cx,yy-cy)/Re
    side=np.clip((xx-cx)/Re*LD[0]+(yy-cy)/Re*LD[1]+.45,0,1)
    im+= (np.exp(-np.clip(rr-1,0,9)*26)*side*.75*(rr>.98))[...,None]*np.array([1.,.6,.25],F32)
    paste(im,e,a,cx,cy); moonb()
    f=splat(~back)*brk; im=im*(1-f*.85)+f
    # impactos
    hit=(~ok)&(r>.955)&(dep>-.15)
    if hit.any():
        b=np.zeros((H,W),F32); np.add.at(b,(np.clip(py[hit].astype(int),0,H-1),np.clip(px[hit].astype(int),0,W-1)),1.)
        b=cv2.GaussianBlur(b,(0,0),2)*7+cv2.GaussianBlur(b,(0,0),9)*22; im+=brk*np.clip(b,0,1.6)[...,None]*np.array([.12,.5,1.],F32)
    return im
# S5: anillo visto desde la ciudad de noche
def s5(t,d):
    im=G['la'].get(5+t*18); y,x=np.mgrid[0:H,0:W].astype(F32); hor=525*1.0
    if 'ring' not in G:
        hz=905.; cx,cy=430.,1560.; r=np.hypot((x-cx)*.92,(y-cy)); r0,r1=980.,1400.
        q=(r-r0)/(r1-r0); rg=np.random.default_rng(8); n=gaussian_filter(rg.standard_normal(3000),7)*2.2+gaussian_filter(rg.standard_normal(3000),25)*7+gaussian_filter(rg.standard_normal(3000),70)*16
        dn=np.clip(.62+.33*np.interp(np.clip(q,0,1)*2999,np.arange(3000),n),.04,1.15)*ss(0,.05,q)*(1-ss(.93,1,q))
        th=np.arctan2(y-cy,x-cx); g2=gaussian_filter(rg.standard_normal((H,W)).astype(F32),.8)*.35+1
        shadow=1-.9*ss(-1.02,-.90,th)*(1-ss(-.62,-.50,th))
        G['ring']=(dn*g2*shadow)[...,None].astype(F32); G['sm']=np.clip((hz-y)/60,0,1)[...,None]
        G['ext']=np.exp(-np.clip(hz-y,0,None)/190)[...,None]
    m=G['sm']; sk=im*np.array([.55,.38,.30],F32)*.55+G['stars'][:,300:300+W]*.5*(1-G['ext'])
    k=float(ss(0,.9,t)); rg=G['ring']*(1-G['ext']*.8)
    sk=sk*(1-rg*.6*k)+rg*np.array([.80,.90,1.],F32)*.95*k
    fl=im*np.array([.8,.85,.92],F32)
    return vign(sk*m+fl*(1-m),.3)
# S6: gancho del siguiente
PL=[('mercury',4879),('venus_atmosphere',12104),('mars',6779),('jupiter',139822),('saturn',116464),('uranus',50724),('neptune',49244)]
def s6(t,d):
    im=G['stars'][:,2000:2000+W]*.6; top,bot=330,1500; sc=(bot-top)/384400
    e,a=sphere(G['earth'],34,2.2,.3,LD,G['cl']); paste(im,e,a,540,top-46)
    mo=small(28); paste(im,mo[...,:3],mo[...,3:4],540,bot+24)
    yy=float(top)
    for i,(p,D) in enumerate(PL[:4]):
        R=D*sc/2; yy+=R; k=float(ss(.15+i*.28,.6+i*.28,t))
        s,a=sphere(G['pl'][p],max(R,2),1+t*.25,.15,LD); paste(im,s,a*(k>0),540+(1-k)*900*(1 if i%2 else -1),yy); yy+=R
    return im
SC=[s1,s2,s3,s4,s5,s6]
# ---------- textos
def font(sz,w=900):
    f=ImageFont.truetype(A+'font.ttf',sz); f.set_variation_by_axes([w]); return f
def text_layer(t,T):
    L=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(L); si=scene(t,T); a,b=T['cuts'][si],T['cuts'][si+1]
    lab,colr={0:('SIMULACIÓN',(80,170,255)),1:('CÁLCULO REAL',(70,220,120)),2:('SIMULACIÓN',(80,170,255)),3:('SIMULACIÓN',(80,170,255)),4:('SIMULACIÓN',(80,170,255)),5:('PRÓXIMO VÍDEO',(255,205,60))}[si]
    f=font(30,700); w=d.textlength(lab,font=f); x=(W-w)/2
    d.rounded_rectangle((x-52,196,x+w+26,250),27,fill=(10,16,28,190)); d.ellipse((x-32,214,x-14,232),fill=colr); d.text((x,223),lab,font=f,fill='white',anchor='lm')
    u=t-a
    if si==1:
        k=float(ss(.15,.8,u)); hw=508*k; y=880
        d.line((540-hw,y,540+hw,y),fill=(255,210,50,255),width=7)
        for s in(-1,1): d.line((540+s*hw,y-26,540+s*hw,y+26),fill=(255,210,50,255),width=7)
        d.text((540,y-66),f'{int(round(109*k))}°',font=font(104),fill=(255,210,50),anchor='mm',stroke_width=7,stroke_fill=(0,0,0,220))
        if u>.9: d.text((540,1010),'La Luna de verdad: 0,5°',font=font(40,700),fill='white',anchor='mm',stroke_width=5,stroke_fill=(0,0,0,220)); d.ellipse((537,1056,542,1061),fill='white')
    if si==5:
        k=float(ss(1.3,1.6,u)); d.text((540,985),'¿?',font=font(int(20+200*k)),fill=(255,210,50,int(255*k)),anchor='mm')
    for c in T['caps']:
        if c['a']<=t<c['b']:
            ws=c['w']; sz=82
            while True:
                f=font(sz); full=' '.join(x[0] for x in ws); tw=d.textlength(full,font=f)
                if tw<900 or sz<50: break
                sz-=4
            pop=1+.10*(1-float(ss(0,.10,t-c['a']))); f=font(int(sz*pop)); tw=d.textlength(full,font=f); x=(W-tw)/2; y=1240
            for wd,wa,wb in ws:
                on=wa<=t<wb; d.text((x,y),wd,font=f,fill=(255,210,50) if on else 'white',anchor='lm',stroke_width=9,stroke_fill=(0,0,0,235)); x+=d.textlength(wd+' ',font=f)
    return np.asarray(L).astype(F32)/255
def scene(t,T):
    for i in range(len(T['cuts'])-1):
        if t<T['cuts'][i+1]: return i
    return len(T['cuts'])-2
def frame(t,T):
    i=scene(t,T); a,b=T['cuts'][i],T['cuts'][i+1]; im=SC[i](t-a,b-a)
    if i==3 and t-a<9: # sacudida al romperse
        p=(t-a)/(b-a); k=float(ss(.08,.14,p)*(1-ss(.2,.4,p)))*9
        if k>.2: im=cv2.warpAffine(im.astype(F32),np.array([[1,0,k*math.sin(t*71)],[0,1,k*math.cos(t*57)]],F32),(W,H),borderMode=cv2.BORDER_REFLECT)
    im=np.clip(im,0,1)
    fl=max(0,1-(t-a)/.13)*.35 if i in(3,4) else 0
    im=im*(1-fl)+fl
    L=text_layer(t,T); al=L[...,3:4]; im=im*(1-al)+L[...,2::-1]*al
    if T['cuts'][-1]-t<.12: im=im*.9
    n=np.random.default_rng(int(t*1000)).standard_normal((H//2,W//2)).astype(F32); im+=cv2.resize(n,(W,H))[...,None]*.010
    return (np.clip(im,0,1)*255+.5).astype(np.uint8)
def part(a):
    k,f0,f1,T,out=a; init(); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
    for f in range(f0,f1): p.stdin.write(frame(f/FPS,T).tobytes())
    p.stdin.close(); p.wait(); return out
def sim(n=420,N=110000):
    if os.path.exists(A+'sim.npy'): return
    r=np.random.default_rng(4); q=r.standard_normal((N,3)); q/=np.linalg.norm(q,axis=1)[:,None]; q*=(.273*r.random(N)**(1/3))[:,None]
    a=1.3355; w=a**-1.5; ph=math.radians(-62); c=np.array([a*math.cos(ph),a*math.sin(ph),0]); P=q+c
    V=np.cross([0,0,w],P)+r.standard_normal((N,3))*.028   # rotacion sincronica
    T=2*math.pi/w; dt=T/240; tot=9.0; out=[]; alive=np.ones(N,bool)
    # el tiempo se acelera tras la rotura
    ts=np.array([tot*(.03*x+.97*x**1.9) for x in np.linspace(0,1,n)])*T; k=0; t=0
    acc=lambda P:-P/np.maximum(np.linalg.norm(P,axis=1),.5)[:,None]**3
    # ligera friccion por colisiones: circulariza hacia el plano
    A0=acc(P)
    while k<n:
        while k<n and ts[k]<=t: out.append(P.astype(F32).copy()); k+=1
        V+=A0*dt/2; P=P+V*dt*alive[:,None]; A0=acc(P); V+=A0*dt/2
        rr=np.linalg.norm(P,axis=1); alive&=rr>.93
        rh=P/rr[:,None]; th=np.cross([0,0,1],rh); th/=np.maximum(np.linalg.norm(th,axis=1),1e-6)[:,None]; vc=th*(rr**-.5)[:,None]
        g=.0009*min(t/T,3); V+=(vc-V)*g; t+=dt
    np.save(A+'sim.npy',np.array(out,F32))
if __name__=='__main__':
    T=json.load(open(sys.argv[1])); moon_disc(); sim()
    if sys.argv[2]=='--still':
        init(); fr=[cv2.resize(frame(float(x),T),(432,768),interpolation=cv2.INTER_AREA) for x in sys.argv[3:]]
        while len(fr)%4: fr.append(np.zeros_like(fr[0]))
        cv2.imwrite(A+'still.jpg',np.vstack([np.hstack(fr[i:i+4]) for i in range(0,len(fr),4)]))
    else:
        n=int(T['cuts'][-1]*FPS); K=12; e=[n*i//K for i in range(K+1)]; o=sys.argv[2]
        fs=Pool(4,maxtasksperchild=1).map(part,[(i,e[i],e[i+1],T,f'{A}part{i:02d}.mp4') for i in range(K)],chunksize=1)
        open(A+'parts.txt','w').write(''.join(f"file '{f}'\n" for f in fs))
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',A+'parts.txt','-i',A+'mix.wav','-c:v','copy','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',o],check=True)
