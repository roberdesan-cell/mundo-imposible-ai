"""Short 5: cómo sonaría el Sol, contado con un vaso de agua junto a una ventana."""
import sys,json,subprocess,os; AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(AQUI,'../../motor'))
from render import *
from scipy.spatial import cKDTree
A2=AQUI+'/assets/'; AM=(255,210,50); C3=lambda *a:np.array(a,F32); MESA=1150; VX0,VX1,VY0=70,1010,70; SX,SY=735,430
def ruido(n,s,r): q=gaussian_filter(r.standard_normal((n,n)).astype(F32),s,mode='wrap'); return q/q.std()
def rep(t,x,y): N=t.shape[0]; return cv2.remap(t,np.mod(x,N-1).astype(F32),np.mod(y,N-1).astype(F32),cv2.INTER_LINEAR)
def ciudad():
    r=np.random.default_rng(4); d=np.zeros((MESA,W,3),F32); n=np.zeros((MESA,W,3),F32); a=np.zeros((MESA,W),F32); x=-20
    for capa,(h0,h1,cd) in enumerate([(200,330,C3(.74,.63,.52)),(90,220,C3(.50,.38,.28))]):
        x=-20
        while x<W:
            w=int(r.integers(70,150)); h=int(r.integers(h0,h1)); y=MESA-h; x0,x1=max(x,0),min(x+w,W)
            if x1>x0:
                c=cd*r.uniform(.9,1.1); d[y:,x0:x1]=c; d[y:,max(x1-int(w*.3),x0):x1]=c*.84; n[y:,x0:x1]=C3(.075,.050,.038)*(1+capa*.3); a[y:,x0:x1]=1
                for yy in range(y+14,MESA-8,24):
                    for xx in range(x0+10,x1-14,20):
                        d[yy:yy+12,xx:xx+9]*=.80
                        if r.random()<.30: n[yy:yy+12,xx:xx+9]=C3(.30,.62,.92)*r.uniform(.45,1)
            x+=w+int(r.integers(-6,8))
    return d,n,a[...,None]
def init():
    r=np.random.default_rng(3); G['cd'],G['cn'],G['ca']=ciudad(); G['n1']=ruido(1024,5,r); G['n2']=ruido(1024,26,r); G['n3']=ruido(1024,1.6,r)
    q=sum(ruido(1024,s,r)*k for s,k in((5,.35),(14,.6),(38,1.),(90,1.1))); G['nube']=np.clip((q-.55)/1.9,0,1)
    G['earth']=rd('e_earth_atmos_2048.jpg'); G['stars']=cv2.resize(rd('ns.jpg'),(3840,1920)); G['pts']=r.random((900,2)); G['ph']=r.random((900,2))*6.28
    y,x=np.mgrid[0:H,0:W].astype(F32); G['x'],G['y']=x,y
    w=rep(G['n1'],x*.22,y*3.2)*.05+rep(G['n2'],x*.35,y*2.2)*.07+.02*np.sin(y*.11+rep(G['n2'],x*.5,y)*2.5); G['mad']=(C3(.20,.33,.50)*(1+w[...,None]))
def vista(t,luz,sol=1.,amp=1.):
    """lo que se ve por la ventana; luz 1 día, 0 noche"""
    x,y=G['x'][:MESA],G['y'][:MESA]; u=(y/MESA)[...,None]; dia=C3(.80,.50,.22)*(1-u)+C3(.95,.86,.72)*u
    n=rep(G['nube'],x*1.1+t*12,y*2.2+60); k=(n*.75)[...,None]; dia=dia*(1-k)+.98*k
    d=np.hypot(x-SX,y-SY); dia=dia+(np.exp(-d/60)*1.6+np.exp(-d/260)*.55)[...,None]*C3(.72,.92,1.)*sol; dia=dia+np.clip((66-d)/2,0,1)[...,None]*sol
    dia=dia*(1-G['ca'])+G['cd']*G['ca']; no=G['stars'][300:300+MESA,900:900+W]*1.5+C3(.10,.055,.035)*(.4+u); no=no*(1-G['ca'])+G['cn']*G['ca']; im=dia*luz+no*(1-luz)
    # frentes de sonido: deforman la imagen al pasar
    f=np.sin(d*.060-t*19)*np.exp(-((np.mod(d-t*520,560)-280)/120)**2)*amp; dx,dy=(x-SX)/(d+1),(y-SY)/(d+1)
    im=cv2.remap(im.astype(F32),x+dx*f*11,y+dy*f*11,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); return im*(1+(f*.13)[...,None])
GX,GT,GB,RT,RB=430,690,1372,215,158 # vaso: centro, borde, base, radios
def cuarto(t,luz,amp,sol=1.,hielo=0.,cx=None):
    """ventana, mesa y vaso que tiembla; amp = fuerza del sonido"""
    x,y=G['x'],G['y']; fo=vista(t,luz,sol,amp); im=np.zeros((H,W,3),F32); im[:MESA]=fo
    am=.36+.64*luz; marco=C3(.80,.84,.86)*(.24+.42*luz)*C3(1.15,1.,.92); 
    if hielo>0:
        b=np.minimum(np.minimum(x-VX0,VX1-x),np.minimum(y-VY0,MESA-y)); h=np.clip((hielo*330-b+rep(G['n1'],x,y)*34+rep(G['n2'],x,y)*40)/90,0,1)*(.45+.25*np.clip(rep(G['n3'],x,y)*.5+.5,0,1)); h=(h*(y<MESA))[...,None]; im=im*(1-h)+C3(.42,.36,.31)*(.45+luz)*h
    for (x0,x1,y0,y1) in((0,VX0,0,MESA),(VX1,W,0,MESA),(0,W,0,VY0),(528,552,0,MESA)): im[y0:y1,x0:x1]=marco*(1. if x1-x0>30 else .9)
    for xx in(VX0,VX1-6,528,546): im[VY0:MESA,xx:xx+6]=marco*.62
    # mesa
    m=G['mad'][MESA:]*(.26+.82*luz)*(C3(1.7,1.1,.75) if luz<.5 else 1); yy=y[MESA:]; re=cv2.remap(fo,x[MESA:],np.clip(2*MESA-yy-6,0,MESA-1),cv2.INTER_LINEAR); re=cv2.GaussianBlur(re,(0,0),16); k=(np.exp(-(yy-MESA)/300)*.30)[...,None]; im[MESA:]=m*(1-k)+re*k; im[MESA:MESA+10]*=.6
    # sombra y luz que atraviesa el vaso
    sh=np.exp(-(((x-GX+ (y-GB)*.35)/(RB*1.25))**2)**2)*np.clip((y-GB+20)/30,0,1)*np.exp(-np.clip(y-GB,0,None)/240); im*=(1-.45*luz*sh)[...,None]
    ca=np.exp(-((x-GX+(y-GB)*.35)/(55+14*np.sin(y*.05+t*9*amp)))**2)*np.exp(-((y-GB-120)/80)**2); im+=(ca*luz*(.6+.2*rep(G['n1'],x*2,y*2+t*90*amp)))[...,None]*C3(.45,.7,.85)*.6
    jx=amp*3.0*math.sin(t*83); jy=amp*2.0*math.cos(t*71); X=x-GX-jx; Y=y-jy
    v=np.clip((Y-GT)/(GB-GT),0,1); R=RT+(RB-RT)*v; cur=26*np.sqrt(np.clip(1-(X/RB)**2,0,1)); de=np.clip(R-np.abs(X)+.5,0,1)*(Y>GT)*np.clip(GB-28+cur-Y+.5,0,1); s=X/R
    NA=GT+118; RA=RT+(RB-RT)*(118/(GB-GT)); ey=30.; ag=(Y>NA)*(Y<GB-52+cur*.6)*(np.abs(X)<R-9); rp=amp*(rep(G['n2'],X*1.5+t*60,Y*1.2)*3.2+3*np.sin(Y*.055-t*26))
    # cristal vacío
    c=cv2.remap(im,(GX+X*1.03).astype(F32),Y.astype(F32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*.95
    # agua: lente que da la vuelta a la imagen
    sx=GX-X*(1.35+.9*s*s)+rp*2.2; sy=np.clip(Y*.80+130+rp,0,MESA-12); w=cv2.remap(fo,sx.astype(F32),sy.astype(F32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); w=w*C3(1.,.97,.90)*.93*(1-.45*np.abs(s)[...,None]**5)
    if hielo>0: z=np.clip(.55+.30*rep(G['n2'],X*2,Y*2)+.12*rep(G['n3'],X,Y),0,1)[...,None]*hielo*.55; w=w*(1-z)+C3(.50,.44,.40)*(.35+luz)*z
    c=np.where(ag[...,None],w,c); ed=np.exp(-((1-np.abs(s))*R/7)**2)[...,None]; c=c*(1-.35*ed)+ed*.30*am; h=np.exp(-((s+.70)/.045)**2)*(.35+.25*np.sin(v*5))+np.exp(-((s-.80)/.03)**2)*.25; c+=(h*am)[...,None]*.9
    ba=np.clip((Y-(GB-52+cur*.6))/3,0,1)[...,None]; c=c*(1-ba*.45)+ba*.34*am*(1+.4*np.sin(X*.09))[...,None]
    im=im*(1-de[...,None])+c*de[...,None]
    # superficie con ondas
    q=np.hypot(X/(RA-9),(Y-NA)/ey); el=np.clip((1-q)*ey/1.5,0,1)[...,None]; rr=q*RA; o=(np.sin(rr*.17-t*34)+.7*np.sin(rr*.29+t*41)+.35*np.sin(X*.16+t*29)*np.cos((Y-NA)*.5+t*23))*amp
    yr=np.clip(560+(Y-NA)*4+o*120,0,MESA-1); xr=np.clip(GX+X*1.3+o*30,0,W-1); su=cv2.remap(fo,xr.astype(F32),yr.astype(F32),cv2.INTER_LINEAR); su=su*.72+(np.clip(o,0,2)*.20*am)[...,None]+C3(.10,.08,.05)*am; im=im*(1-el)+su*el
    an=np.exp(-((q-1)*ey/2.2)**2)[...,None]; im+=an*.42*am
    # gotas que saltan
    if amp>.25:
        for k in range(26):
            p=(t*2.1+k*.618)%1.; r0=np.random.default_rng(k+100*int(t*2.1+k*.618)); gx=GX+r0.uniform(-.7,.7)*RA; gy=NA-4*p*(1-p)*r0.uniform(30,120)*amp; cv2.circle(im,(int((gx+jx)*16),int((gy+jy)*16)),int(r0.uniform(2,5)*16),tuple(float(z) for z in C3(1,.98,.94)*(.25+.75*am)),-1,cv2.LINE_AA,4)
    bo=np.abs(np.hypot(X/RT,(Y-GT)/34)-1)*34; im+=np.exp(-(bo/2.6)**2)[...,None]*.60*am
    a=amp*4; return cv2.warpAffine(im.astype(F32),np.array([[1.012,0,a*math.sin(t*61)-6.5],[0,1.012,a*math.cos(t*53)-11]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE)
def zoom(im,x,y,z): return im if z<1.001 else cv2.warpAffine(im,np.array([[z,0,x*(1-z)],[0,z,y*(1-z)]],F32),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def e0(t,d,T): return zoom(cuarto(t,1.,1.35*math.exp(-t*.5)+.35),GX,820,1+.06*t/d)+math.exp(-t*9)*.22
# --- superficie del Sol hirviendo
def e1(t,d,T):
    x,y=G['x'][::2,::2],G['y'][::2,::2]; cx,cy,R=540,1330,760; u,v=(x-cx)/R,(y-cy)/R; r2=u*u+v*v; z=np.sqrt(np.clip(1-r2,0,1)); S=7.2; U=np.arcsin(np.clip(u,-1,1))*S/2+2+rep(G['n2'],x*.5,y*.5+t*14)*.05; V=np.arcsin(np.clip(v,-1,1))*S/2+2-t*.05
    U=U+rep(G['n1'],x,y+t*22)*.018; L=4.; p=G['pts']*L+.045*np.stack([np.sin(G['ph'][:,0]+t*1.7),np.cos(G['ph'][:,1]+t*1.4)],1); q=np.stack([np.mod(U,L).ravel(),np.mod(V,L).ravel()],1); dd,ii=cKDTree(np.mod(p,L),boxsize=L).query(q,k=2,workers=1)
    e=(dd[:,1]-dd[:,0]).reshape(x.shape).astype(F32); g=np.clip(e/.075,0,1)**.55; lum=(.45+.62*g)*(.88+.16*np.sin(ii[:,0].reshape(x.shape)*2.1+t*3.))*(.35+.65*z**.6)
    c=np.stack([np.clip(lum*1.5-1.05,0,1)*.9,np.clip(lum*1.15-.28,0,1),np.clip(lum*1.9,0,1)],-1); a=np.clip((1-np.sqrt(r2))*R/3,0,1)[...,None]; rr=np.clip(np.sqrt(r2)-1,0,9); th=np.arctan2(v,u); co=np.exp(-rr*7)*(1+.35*np.sin(th*23+rep(G['n2'],x,y)*1.5+t*.6)*np.clip(rr*6,0,1)); wv=np.exp(-rr*3.2)*np.clip(np.sin(rr*44-t*13),0,1)**3
    im=(G['stars'][:H,200:200+W][::2,::2]*.5+co[...,None]*C3(.10,.38,.95)*.9+wv[...,None]*C3(.30,.55,.9)*.55)*(1-a)+c*a; im=cv2.resize(im.astype(F32),(W,H),interpolation=cv2.INTER_LINEAR); s=3.5*math.exp(-abs(t-(T['ev']['cien']-T['cuts'][1]))*1.2); return cv2.warpAffine(im,np.array([[1.02,0,s*math.sin(t*70)-10],[0,1.02,s*math.cos(t*64)-19]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE)
def disco(im,cx,cy,R,tex=None,t=0.,on=1.):
    x,y=G['x'],G['y']; u,v=(x-cx)/R,(y-cy)/R; r2=u*u+v*v; z=np.sqrt(np.clip(1-r2,0,1)); a=np.clip((1-np.sqrt(r2))*R/1.5,0,1)[...,None]; rr=np.clip(np.sqrt(r2)-1,0,20)
    if tex is None:
        n=rep(G['n1'],x*3,y*3+t*30)*.05; c=(C3(.35,.78,1.)*(.55+.5*z+n)[...,None])*on+C3(.09,.09,.13)*(.3+z+n*2)[...,None]*(1-on); im=im+((np.exp(-rr*2.2)*.75+np.exp(-rr*.55)*.22)*on)[...,None]*C3(.25,.60,1.)
    else:
        lo=np.arctan2(u,z)/6.283+.30+t*.006; la=.5+np.arcsin(np.clip(v,-1,1))/3.1416; c=cv2.remap(tex,(np.mod(lo,1)*(tex.shape[1]-1)).astype(F32),(la*(tex.shape[0]-1)).astype(F32),cv2.INTER_LINEAR); l=np.clip(-v*.9+z*.35,0,1); c=c*((l*1.25)*on+.10)[...,None]+((1-z)**2*.35*on)[...,None]*C3(1.,.6,.3); im=im+(np.exp(-rr*16)*.35*on)[...,None]*C3(1.,.6,.3)
    return im*(1-a)+c*a
Y1,Y2=470,1205
def e2(t,d,T):
    e=T['ev']; c0=T['cuts'][2]; im=G['stars'][:H,1400:1400+W]*.55; im=disco(im,540,Y1-170,120,t=t); im=disco(im,540,Y2+5,88,G['earth'],t); x,y=G['x'],G['y']
    f=luz2(t,T); yl=Y1+(Y2-110-Y1)*f; tr=np.exp(-((x-300)/5)**2)*(y<yl)*(y>Y1-30)*np.clip(1-(yl-y)/520,.12,1); im+=(tr*.9)[...,None]*C3(.6,.9,1.)+np.exp(-np.hypot(x-300,y-yl)/20)[...,None]*C3(.8,1,1.)*1.6
    g=son2(t,T); ys=Y1+(Y2-110-Y1)*g; b=np.hypot(x-780,(y-ys+60)*1.0); k=np.exp(-((x-780)/62)**2)*(y<ys)*(y>Y1-40)*np.clip(1-(ys-y)/420,0,1)*np.clip(np.sin((ys-y)*.16+((x-780)/62)**2*1.1+t*16),0,1); im+=(k*.9)[...,None]*C3(1.,.75,.35)+np.exp(-np.hypot(x-780,y-ys)/16)[...,None]*C3(1.,.8,.4)*1.2
    return im
def luz2(t,T): a=T['ev']['luz']-T['cuts'][2]; b=T['ev']['minutos']-T['cuts'][2]+.25; return float(np.clip((t-a)/(b-a),0,1))
def son2(t,T): a=T['ev']['sonido']-T['cuts'][2]; b=T['ev']['catorce']-T['cuts'][2]+.45; return float(np.clip((t-a)/(b-a),0,1))
def reloj(t,T): a=T['ev']['apaga']-T['cuts'][3]; b=T['ev']['oscuras']-T['cuts'][3]-.05; return float(np.clip((t-a)/(b-a),0,1))
def e3(t,d,T): k=reloj(t,T); l=0. if k>=1 else 1.; return zoom(cuarto(t+5,l,.55,sol=l),GX,820,1.06)
def e4(t,d,T): return zoom(cuarto(t+12,0.,.8),GX,NAZ,1.06+.55*float(ss(0,1.,t)))
NAZ=800
def e5(t,d,T): # los últimos rugidos siguen viajando
    im=G['stars'][:H,2200:2200+W]*.75; x,y=G['x'],G['y']; cx,cy=540,330; im=disco(im,cx,cy,120,t=t,on=0.); im=disco(im,540,Y2+5,96,G['earth'],t,on=.16); r=np.hypot(x-cx,y-cy); g=anos5(t,T); r0=140+(Y2-90-cy-140)*g*.93
    k=np.clip(np.sin((r-t*150)*.085),0,1)**2*np.clip((r-r0)/40,0,1)*np.clip(1.15-r/1500,0,1); fr=np.exp(-((r-r0)/7)**2); im=im+(k*.42)[...,None]*C3(1.,.66,.30)+(fr*.55)[...,None]*C3(1.,.8,.45); im=disco(im,540,Y2+5,96,G['earth'],t,on=.16)
    s=4; return cv2.warpAffine(im.astype(F32),np.array([[1.012,0,s*math.sin(t*61)-6],[0,1.012,s*math.cos(t*53)-11]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE)
def anos5(t,T): d=T['cuts'][6]-T['cuts'][5]; return float(np.clip((t-.1)/(d-.3),0,1))
def e6(t,d,T): c=T['ev']['calla']-T['cuts'][6]; a=.75*float(np.clip((c-t)/.5,0,1))+.02*float(np.clip(1-(t-c)/.5,0,1)); return zoom(cuarto(t+20,0.,a,hielo=.85),GX,NAZ,1.30-.30*float(ss(0,d,t)))
ES=[e0,e1,e2,e3,e4,e5,e6]
LAB=[('SIMULACIÓN',1),('ESTIMACIÓN',0),('CÁLCULO · DISTANCIAS SIN ESCALA',0),('CÁLCULO · 8 MIN EN SEGUNDOS',0),('SIMULACIÓN',1),('CÁLCULO · 14 AÑOS EN SEGUNDOS',0),('SIMULACIÓN',1)]
def capa(t,T):
    i=scene(t,T); u=t-T['cuts'][i]; e=T['ev']; L=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(L)
    def tx(p,s,z,c=(255,255,255),an='mm',we=900,sw=8,al=255): d.text(p,s,font=font(int(z),we),fill=tuple(c)+(al,),anchor=an,stroke_width=sw,stroke_fill=(0,0,0,int(225*al/255)))
    lab,q=LAB[i]; f=font(30,700); ww=d.textlength(lab,font=f); x=(W-ww)/2; d.rounded_rectangle((x-52,91,x+ww+26,145),27,fill=(10,16,28,215)); d.ellipse((x-32,109,x-14,127),fill=[(70,220,120),(80,170,255)][q]); d.text((x,118),lab,font=f,fill='white',anchor='lm')
    pop=lambda t0:1+.35*(1-float(ss(0,.18,t-t0)))
    if i==1:
        for k,(n,db,t0) in enumerate((('conversación',60,T['cuts'][1]+.25),('tráfico',80,T['cuts'][1]+.8),('EL SOL',100,e['cien']-.1))):
            z=float(ss(0,.35,t-t0)); y=235+k*92; c=AM if k==2 else (235,238,245)
            if z>0:
                tx((400,y),n,46 if k<2 else 52,c,'rm',900,7); d.rounded_rectangle((430,y-20,430+4.1*db*z,y+20),10,fill=c+(255,),outline=(0,0,0,220),width=3); tx((430+4.1*db*z+16,y),f'{int(db*z)} dB',46 if k<2 else 52*pop(t0),c,'lm',900,7)
    if i==2:
        a,b=luz2(u,T),son2(u,T); tx((300,Y1-62),'LUZ',50); tx((780,Y1-62),'SONIDO',50)
        m=int(round(499*a)); tx((235,Y2+20),f'{m//60} min {m%60:02d} s',50*(pop(e['minutos']+.25) if a>=1 else 1),AM)
        tx((845,Y2+20),f'{13.8*b:.1f} años'.replace('.',','),50*(pop(e['catorce']+.45) if b>=1 else 1),AM if b>0 else (200,205,215))
    if i==3 and t>=e['apaga']:
        k=reloj(u,T); m=int(499*k); tx((540,240),f'{m//60}:{m%60:02d}',130,AM if k<1 else (255,90,80),sw=11); tx((540,332),'desde que se apagó',40,(240,243,250),we=700)
    if i==5: a=13.8*anos5(u,T); tx((790,620),f'{a:.1f}'.replace('.',','),130,AM,sw=11); tx((790,712),'años después',42,(240,243,250),we=700)
    cy=1400 if i in(1,2,5) else 1490
    for cp in T['caps']:
        if cp['a']<=t<cp['b']:
            ws=cp['w']; sz=80; full=' '.join(x[0] for x in ws)
            while d.textlength(full,font=font(sz))>900: sz-=4
            f=font(int(sz*(1+.10*(1-float(ss(0,.10,t-cp['a'])))))); x=(W-d.textlength(full,font=f))/2
            for wd,wa,wb in ws: d.text((x,cy),wd,font=f,fill=AM if wa<=t<wb else 'white',anchor='lm',stroke_width=9,stroke_fill=(0,0,0,235)); x+=d.textlength(wd+' ',font=f)
    return np.asarray(L).astype(F32)/255
def frame(t,T):
    i=scene(t,T); a,b=T['cuts'][i],T['cuts'][i+1]; im=np.clip(ES[i](t-a,b-a,T),0,1); L=capa(t,T); al=L[...,3:4]; im=im*(1-al)+L[...,2::-1]*al
    n=np.random.default_rng(int(t*1000)).standard_normal((H//2,W//2)).astype(F32); im=im+cv2.resize(n,(W,H))[...,None]*.008
    return (np.clip(im,0,1)*255+.5).astype(np.uint8)
def part(a):
    f0,f1,T,out=a; init(); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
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
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',A2+'parts.txt','-i',A2+'mix.wav','-c:v','copy','-af','volume=0.5dB','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',sys.argv[2]],check=True)
