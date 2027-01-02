"""Short 6: la Luna se frena y cae. Cámara fija en un puerto; tamaño de la Luna calculado con la caída real."""
import sys,json,subprocess,os; AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(AQUI,'../../motor'))
from render import *
A2=AQUI+'/assets/'; AM=(255,210,50); C3=lambda *a:np.array(a,F32); YH=1120.; MX,MY=600.,470.; GR=90. # GR: píxeles por grado
MU=6.674e-11*(5.972e24+7.342e22); D0=3.844e8; RC=6.371e6+1.7374e6
_r=np.geomspace(RC,D0,20000); _t=np.sqrt(D0**3/(2*MU))*(np.sqrt(_r/D0*(1-_r/D0))+np.arccos(np.sqrt(_r/D0))); TC=_t[0]
dist=lambda s:float(np.interp(s,_t[::-1],_r[::-1])); ang=lambda s:2*math.degrees(math.asin(min(.999,1.7374e6/(dist(s)-6.371e6)))); RAD=lambda s:ang(s)*GR/2
R0=RAD(0); DIA=86400.
def ruido(n,s,r): q=gaussian_filter(r.standard_normal((n,n)).astype(F32),s,mode='wrap'); return q/q.std()
def rep(t,x,y): N=t.shape[0]; return cv2.remap(t,np.mod(x,N-1).astype(F32),np.mod(y,N-1).astype(F32),cv2.INTER_LINEAR)
def puerto():
    """casas del puerto (RGBA), faro aparte"""
    S=2; im=np.zeros((H,W,4),F32); lu=np.zeros((H,W),F32); r=np.random.default_rng(9)
    def rect(x0,y0,x1,y1,c): im[int(y0):int(y1),max(int(x0),0):max(0,min(int(x1),W))]=np.append(c,1)
    def poli(p,c): m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(p,np.int32)],255,cv2.LINE_AA); a=(m.astype(F32)/255)[...,None]; im[:]=im*(1-a)+np.append(c,1).astype(F32)*a
    pal=[C3(.20,.23,.30),C3(.27,.25,.22),C3(.20,.27,.33),C3(.30,.30,.30),C3(.24,.20,.19)]
    # ladera
    p=[(0,1330)]+[(x,1330-300*math.exp(-((x+40)/330)**2)-12*math.sin(x/37)) for x in range(0,760,8)]+[(760,1330)]; poli(p,C3(.07,.065,.055))
    for fila,(yb,xm,esc) in enumerate([(1120,210,.62),(1185,340,.75),(1255,500,.88),(1335,690,1.)]):
        x=-30
        while x<xm:
            w=r.uniform(80,125)*esc; h=r.uniform(85,150)*esc; c=pal[int(r.integers(5))]*r.uniform(.65,.95)*(.75+.1*fila); rect(x,yb-h,x+w,yb,c); rect(x+w*.72,yb-h,x+w,yb,c*.72)
            poli([(x-6,yb-h),(x+w*.5,yb-h-32*esc),(x+w+6,yb-h)],C3(.12,.14,.24)*r.uniform(.8,1.1))
            for yy in np.arange(yb-h+16*esc,yb-22*esc,34*esc):
                for xx in np.arange(x+12*esc,x+w-16*esc,27*esc):
                    o=r.random()<.55; rect(xx,yy,xx+12*esc,yy+17*esc,C3(.35,.70,.98) if o else c*.45)
                    if o: lu[int(yy):int(yy+17*esc),max(int(xx),0):max(int(xx+12*esc),0)]=1
            x+=w+r.uniform(-3,7)
    rect(0,1335,730,1385,C3(.13,.12,.12)); rect(0,1335,730,1341,C3(.22,.21,.20))
    for x in range(40,730,110): rect(x,1300,x+4,1336,C3(.05,.05,.05)); cv2.circle(lu,(x+2,1298),5,1.,-1); im[1292:1304,x-4:x+8]=np.append(C3(.55,.85,1.),1)
    # faro sobre una roca
    poli([(800,1165),(835,1128),(880,1112),(950,1106),(1010,1118),(1060,1150),(1080,1165)],C3(.06,.055,.05)); poli([(918,1112),(926,935),(964,935),(972,1112)],C3(.42,.42,.44))
    for k in(0,2): poli([(919+k*2.3,1075-k*58),(921.5+k*2.3,1075-k*58-29-15),(968.5-k*2.3,1075-k*58-44),(971-k*2.3,1075-k*58)],C3(.16,.14,.42))
    rect(916,926,974,936,C3(.10,.10,.10)); rect(930,900,960,926,C3(.45,.8,1.)); poli([(924,901),(945,878),(966,901)],C3(.12,.11,.30))
    hg=cv2.GaussianBlur(lu,(0,0),9)+.5*cv2.GaussianBlur(lu,(0,0),30); return im,hg
def init():
    r=np.random.default_rng(3); G['n1']=ruido(1024,2.2,r); G['n2']=ruido(1024,7,r); G['n3']=ruido(1024,26,r); q=sum(ruido(1024,s,r)*k for s,k in((5,.35),(14,.6),(38,1.),(90,1.1))); G['nube']=np.clip((q-.55)/1.9,0,1); G['esp']=sum(ruido(1024,s,r)*k for s,k in((1.6,.5),(4,.8),(12,1.),(34,.9)))
    G['stars']=cv2.resize(rd('ns.jpg'),(3840,1920)); G['luna']=moon_disc(); G['m2']=cv2.resize(G['luna'][...,:4],(500,500),interpolation=cv2.INTER_AREA); G['earth']=rd('e_earth_atmos_2048.jpg'); G['cl']=cv2.resize(cv2.imread(A+'e_earth_clouds_1024.png',-1).astype(F32)[...,3]/255,(2048,1024)); G['pu'],G['hg']=puerto(); G['y'],G['x']=np.mgrid[0:H,0:W].astype(F32)
def luna(R,cx,cy,w=W,h=H):
    b=G['m2'] if R<240 else G['luna'][...,:4]; n=b.shape[0]; s=2*R/n; M=np.array([[s,0,cx-R],[0,s,cy-R]],F32)
    if s<.6: b=cv2.resize(b,None,fx=max(s,4/n),fy=max(s,4/n),interpolation=cv2.INTER_AREA); s=2*R/b.shape[0]; M=np.array([[s,0,cx-R],[0,s,cy-R]],F32)
    return cv2.warpAffine(b,M,(w,h),flags=cv2.INTER_LINEAR)
def escena(t,R,wl=1420.,ola=0.,cal=0.,mult=1.):
    """puerto de noche. R: radio de la Luna en píxeles; wl: nivel del agua; ola: altura del oleaje; mult: brillo de las estrellas"""
    x,y=G['x'],G['y']; L=min(1.,.20+.14*math.log2(max(R/R0,1))); cy=MY+max(0,R-430)*.0; u=np.clip(y/YH,0,1)
    im=C3(.10,.050,.030)*(1-u)[...,None]+C3(.20,.120,.085)*u[...,None]; im=im*(.55+1.3*L)+G['stars'][:H,700:700+W]*max(0,.95-L*1.1)*mult*(1-u*.6)[...,None]
    d=np.hypot(x-MX,y-cy); gl=np.exp(-np.clip(d-R,0,None)/(70+R*.5))*(.28+.25*L); im=im+gl[...,None]*C3(.62,.56,.50)*.55
    m=luna(R,MX,cy); a=m[...,3:4]; c=m[...,:3]*(1.25-.3*min(1,R/700))+.05
    if cal>0: c=c+(np.clip((y-cy)/R,0,1)**2*cal)[...,None]*C3(.05,.22,.55)*.6
    im=im*(1-a)+c*a; n=rep(G['nube'],x*1.3+t*9,y*2.6+200)*np.clip((y-200)/700,0,1)*.45*(1-.5*min(1,R/400)); im=im*(1-n[...,None])+C3(.34,.29,.26)*(.35+L)*n[...,None]
    hz=np.exp(-((y-YH)/50)**2)[...,None]*.25; im=im*(1-hz)+C3(.24,.17,.13)*(.6+L)*hz
    # mar del fondo
    sea=y>YH; dd=(y-YH)+3; z=9000/dd; w=rep(G['n1'],(x-540)*z/260*5+t*8,z*26+t*14)*np.clip(dd/60,0,1)+rep(G['n2'],(x-540)*z/260*3-t*6,z*12+t*9)*.8
    ca=np.exp(-((x-MX+w*6)/(26+min(R,500)*.75+dd*.16))**2); gr=np.clip(w*.55+.42,0,1.6)**2; ag=C3(.13,.080,.052)*(.55+1.1*L)*(1+w*.10)[...,None]+(ca*gr*(.28+.75*L)*np.exp(-dd/520))[...,None]*C3(.80,.78,.74); im=np.where(sea[...,None],ag,im)
    # casas y luces
    lz=.55+1.5*L; p=G['pu']; on=np.clip((wl-1060)/300,0,1); pc=p[...,:3]*lz; im=im*(1-p[...,3:4])+pc*p[...,3:4]; im=im+(G['hg']*.75*on)[...,None]*C3(.28,.62,1.)
    # haz del faro
    an=t*1.5; fx,fy=945,913; k=math.cos(an); th=np.arctan2(y-fy,x-fx); ob=math.pi if k>0 else 0.; df=np.abs(np.angle(np.exp(1j*(th-ob)))) if False else np.abs(np.arctan2(y-fy,(fx-x) if k>0 else (x-fx))); r=np.hypot(x-fx,y-fy)
    im=im+(np.exp(-(df/.035)**2)*np.exp(-r/520)*abs(k)**.7*.50*(wl>950)+np.exp(-r/16)*1.0)[...,None]*C3(.72,.93,1.)
    # agua del puerto, sube con la marea
    yw=wl+ola*(.55*np.sin(x/190+t*2.1)+.30*np.sin(x/83-t*3.1)+.18*rep(G['n3'],x*.6+t*60,x*0+40)); k=np.clip((y-yw)/2,0,1)[...,None]; q=y-yw; w2=rep(G['n2'],x*.55+t*22,q*2.0-t*30)+.6*rep(G['n1'],x*.7-t*30,q*2.6); ca=np.exp(-((x-MX)/(60+min(R,600)*.8+q*.25))**2); ne=C3(.115,.072,.045)*(.55+1.2*L)*(1+w2*.14)[...,None]*(1-.35*np.clip(q/700,0,1))[...,None]+(ca*np.clip(w2*.5+.15,0,1.4)**2*(.30+.7*L))[...,None]*C3(.75,.74,.70)*.55
    im=im*(1-k)+ne*k; es=np.exp(-((y-yw-4-rep(G['esp'],x*1.5+t*50,y*1.5)*(3+ola*.10))/(3+ola*.16))**2)*min(1,.35+ola/40); im=im*(1-es[...,None]*.85)+C3(.80,.78,.74)*(.35+.75*L)*es[...,None]*.85
    return im
def camara(z):
    """transformación de zoom que va de la vista general (z=1) a la Luna centrada"""
    k=min(1,(z-1)/2.5); k=k*k*(3-2*k); tx=MX+(W/2-MX)*k; ty=MY+(800-MY)*k; return np.array([[z,0,tx-z*MX],[0,z,ty-z*MY]],F32)
def tele(t,R,z,**kw):
    im=escena(t,R,mult=max(z,1)**-1.3,**kw)
    if z<=1.001: return im
    M=camara(z); im=cv2.warpAffine(im.astype(F32),M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); m=luna(R*z,M[0,2]+z*MX,M[1,2]+z*MY); a=m[...,3:4]; return im*(1-a)+(m[...,:3]*1.25+.05)*a   # la Luna se redibuja nítida
Z0=13.
def e0(t,d,T): # empieza pegado a la Luna y se aleja
    f=T['ev']['frena']; k=float(ss(f+.35,d-.15,t)); z=math.exp(math.log(Z0)*(1-k)); s=5*math.exp(-abs(t-f)*7); im=tele(t,R0,z); return cv2.warpAffine(im.astype(F32),np.array([[1,0,s*math.sin(t*90)],[0,1,s*math.cos(t*77)]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE)
def s1(t,T): d=T['cuts'][2]-T['cuts'][1]; return DIA*float(np.clip((t-.2)/(d*.55),0,1))
def e1(t,d,T): z=1+5.*float(ss(d*.30,d*.62,t)); return tele(t+4,RAD(s1(t,T)),z)
def s2(t,T): d=T['ev']['doble']-T['cuts'][2]; return DIA*(1+3*float(np.clip((t-.1)/max(d,.1),0,1)))
def e2(t,d,T): m=T['ev']['tira']-T['cuts'][2]; k=float(ss(m-.2,d-.3,t)); z=1+1.6*(1-float(ss(m-.6,m+.3,t))); return tele(t+9,RAD(s2(t,T)),z,wl=1420-95*k,ola=4+14*k)
def s3(t,d): return TC-3600*(1-.84*float(np.clip(t/(d-.1),0,1))**.9)
def e3(t,d,T):
    m=T['ev']['traga']-T['cuts'][3]; k=float(ss(m-.5,d+.2,t)); R=RAD(s3(t,d)); q=2+5*t/d; im=escena(t+14,R,wl=1325-330*k,ola=18+46*k,cal=.5*t/d); return cv2.warpAffine(im.astype(F32),np.array([[1.02,0,q*math.sin(t*61)-11],[0,1.02,q*math.cos(t*53)-19]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE)
# --- desde el espacio, a escala
RT,TX,TY=470.,540.,1290.
def tierra(im,t,dan=0.,ix=0.):
    x,y=G['x'],G['y']; u,v=(x-TX)/RT,(y-TY)/RT; r2=u*u+v*v; z=np.sqrt(np.clip(1-r2,0,1)); a=np.clip((1-np.sqrt(r2))*RT/1.5,0,1)[...,None]; rr=np.clip(np.sqrt(r2)-1,0,9); ti=.55; Y=v*math.cos(ti)+z*math.sin(ti)*-1; Z=z*math.cos(ti)+v*math.sin(ti)
    lo=np.mod(np.arctan2(u,Z)/6.2832+.27+t*.004,1)*2047; la=(.5+np.arcsin(np.clip(Y,-1,1))/3.1416)*1023; c=cv2.remap(G['earth'],lo.astype(F32),la.astype(F32),cv2.INTER_LINEAR); k=cv2.remap(G['cl'],lo.astype(F32),la.astype(F32),cv2.INTER_LINEAR)[...,None]; l=np.clip(-u*.55-v*.35+z*.72,0,1)[...,None]; c=(c*(1-k)+k*.95)*(l*1.2+.03)+((1-z)**2.5)[...,None]*l*C3(1.,.65,.35)*.9
    if dan>0: # roca fundida que se extiende desde el punto del golpe
        g=np.arccos(np.clip(-v,-1,1))+rep(G['n3'],x*.9,y*.9)*.07+rep(G['n2'],x,y)*.025; f=dan*2.4; n=rep(G['esp'],x*1.1+t*6,y*1.1)*.16; q=np.clip((f-g)/.10,0,1); ho=np.clip(1.15-(g/f)*.45+n,0,1.4)*q; lv=np.stack([np.clip(ho*1.8-1.25,0,1),np.clip(ho*1.35-.35,0,1),np.clip(ho*1.6,0,1.2)],-1); c=c*(1-q[...,None])+lv*q[...,None]; fr=np.exp(-((g-f)/.05)**2); c=c+fr[...,None]*C3(.55,.85,1.)
    im=im+(np.exp(-rr*26)*.6)[...,None]*C3(1.,.62,.30)*np.clip(-u*.5-v*.4+.5,0,1)[...,None]
    return im*(1-a)+c*a
RL=RT*1737.4/6371
def espacio(t): return G['stars'][:H,2300:2300+W]*.8
def e4(t,d,T): # los últimos 16 minutos, a escala
    s=TC-600*(1-float(np.clip(t/d,0,1))); h=dist(s)/6.371e6*RT; cy=TY-h; im=tierra(espacio(t),t); m=luna(RL,TX,cy); im=im*(1-m[...,3:4])+m[...,:3]*1.2*m[...,3:4]; g=np.exp(-np.hypot(G['x']-TX,G['y']-(TY-RT))/60)*max(0,1-(h-RT-RL)/90); return im+g[...,None]*C3(.5,.8,1.)
def e5(t,d,T):
    im=espacio(t); k=1-math.exp(-t*.55); x,y=G['x'],G['y']; n=rep(G['esp'],(x-TX)*300/(200+500*k),(y-TY+RT)*300/(200+500*k)+t*9); y0=TY-RT+230; th=np.arctan2(x-TX,-(y-y0)); r=np.hypot(x-TX,y-y0); R=330+640*k; ey=np.clip(1.12-r/R+n*.12,0,.86)*np.exp(-(th/1.25)**4); f=np.clip(ey*1.7,0,1.5); im=im+np.stack([np.clip(f*1.5-.95,0,1),np.clip(f*1.25-.30,0,1),np.clip(f*1.3,0,1.2)],-1)*(1-.35*t/d)
    hund=min(1,t/.9); cy=TY-RT-RL+hund*RL*1.9
    if hund<1: m=luna(RL,TX,cy); im=im*(1-m[...,3:4])+(m[...,:3]+C3(.1,.4,.9)*hund)*m[...,3:4]
    im=tierra(im,t+4,dan=.06+.94*float(np.clip(t/(d*.92),0,1))**.8)
    for q in range(90): # escombros
        rg=np.random.default_rng(q); a=rg.normal(0,.75); ve=rg.uniform(90,330); p=t*ve*(1-.06*t); xx=TX+math.sin(a)*(60+p); yy=TY-RT+30-math.cos(a)*(40+p); cv2.circle(im,(int(xx*16),int(yy*16)),int(rg.uniform(1.5,6)*16),tuple(float(z) for z in C3(.25,.62,1.)*rg.uniform(.5,1.1)),-1,cv2.LINE_AA,4)
    s=18*math.exp(-t*1.3); im=cv2.warpAffine(im.astype(F32),np.array([[1.03,0,s*math.sin(t*77)-16],[0,1.03,s*math.cos(t*63)-28]],F32),(W,H),borderMode=cv2.BORDER_REPLICATE); return im+math.exp(-t*5.)*.9
def e6(t,d,T): k=float(ss(0,d-.05,t)); return tele(t-d,R0,math.exp(math.log(Z0)*k))
ES=[e0,e1,e2,e3,e4,e5,e6]
LAB=[('SIMULACIÓN',1),('CÁLCULO · LUNA A ESCALA',0),('CÁLCULO · LUNA A ESCALA',0),('SIMULACIÓN · LUNA A ESCALA',1),('CÁLCULO · A ESCALA',0),('SIMULACIÓN',1),('SIMULACIÓN',1)]
def capa(t,T):
    i=scene(t,T); u=t-T['cuts'][i]; dd=T['cuts'][i+1]-T['cuts'][i]; e=T['ev']; L=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(L)
    def tx(p,s,z,c=(255,255,255),an='mm',we=900,sw=8,al=255): d.text(p,s,font=font(int(z),we),fill=tuple(c)+(int(al),),anchor=an,stroke_width=sw,stroke_fill=(0,0,0,int(225*al/255)))
    lab,q=LAB[i]; f=font(30,700); ww=d.textlength(lab,font=f); x=(W-ww)/2; d.rounded_rectangle((x-52,91,x+ww+26,145),27,fill=(10,16,28,215)); d.ellipse((x-32,109,x-14,127),fill=[(70,220,120),(80,170,255)][q]); d.text((x,118),lab,font=f,fill='white',anchor='lm')
    pop=lambda t0:1+.35*(1-float(ss(0,.18,t-t0)))
    def aro(z): # contorno de la Luna normal
        M=camara(z); cx,cy,R=M[0,2]+z*MX,M[1,2]+z*MY,R0*z
        for k in range(0,360,20): d.arc((cx-R-3,cy-R-3,cx+R+3,cy+R+3),k,k+11,fill=AM+(255,),width=5 if z>1.5 else 3)
        return cx,cy,R
    if i==1:
        s=s1(u,T); tx((60,225),f'DÍA {min(int(s/DIA)+ (0 if s<DIA else 0),1)}',88,an='lm'); z=1+5.*float(ss(dd*.30,dd*.62,u)); al=ss(dd*.55,dd*.65,u)
        if al>0: cx,cy,R=aro(z); tx((540,cy+R+75),'+3 %',100*pop(e['tres']-.1),AM,al=255*al); tx((540,cy-R-50),'tamaño normal',40,AM,we=700,al=255*al)
    if i==2:
        s=s2(u,T); tx((60,225),f'DÍA {int(s/DIA+1e-6)}',88,an='lm'); m=e['tira']-T['cuts'][2]; z=1+1.6*(1-float(ss(m-.6,m+.3,u))); aro(z)
        if t>=e['doble']-.1 and u<m-.3: tx((540,1190),'EL DOBLE',90*pop(e['doble']-.1),AM)
        if t>=e['nueve']-.1: tx((300,880),'×9',150*pop(e['nueve']-.1),AM,sw=11); tx((300,975),'fuerza de marea',40,(235,238,245),we=700)
    if i==3: q=max(0,(TC-s3(u,dd))/60); tx((540,225),f'faltan {int(round(q))} min',80,AM if q>20 else (255,90,80),sw=10)
    if i==4: q=600*(1-float(np.clip(u/dd,0,1))); tx((60,235),f'{int(q//60)}:{int(q%60):02d}',110,(255,90,80),'lm',sw=11)
    if i==5 and t>=e['mil']-.5: tx((540,235),'35.000 km/h',100*pop(e['mil']-.5),AM,sw=11)
    cy=1490 if i not in(4,5) else 1470
    for cp in T['caps']:
        if cp['a']<=t<cp['b']:
            ws=cp['w']; sz=80; full=' '.join(x[0] for x in ws)
            while d.textlength(full,font=font(sz))>900: sz-=4
            f=font(int(sz*(1+.10*(1-float(ss(0,.10,t-cp['a'])))))); x=(W-d.textlength(full,font=f))/2
            for wd,wa,wb in ws: d.text((x,cy),wd,font=f,fill=AM if wa<=t<wb else 'white',anchor='lm',stroke_width=9,stroke_fill=(0,0,0,235)); x+=d.textlength(wd+' ',font=f)
    return np.asarray(L).astype(F32)/255
def frame(t,T):
    i=scene(t,T); a,b=T['cuts'][i],T['cuts'][i+1]; im=np.clip(ES[i](t-a,b-a,T),0,1); L=capa(t,T); al=L[...,3:4]; im=im*(1-al)+L[...,2::-1]*al
    n=np.random.default_rng(int(t*1000)).standard_normal((H//2,W//2)).astype(F32); im=im+cv2.resize(n,(W,H))[...,None]*.006
    return (np.clip(im,0,1)*255+.5).astype(np.uint8)
def part(a):
    f0,f1,T,out=a; init(); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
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
