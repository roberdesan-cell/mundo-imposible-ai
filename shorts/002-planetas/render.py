"""Short 2: caben todos los planetas? Reutiliza el motor del Short 1."""
import sys,json,subprocess,os; AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(AQUI,'../../motor'))
import render as B
from render import *
A2=AQUI+'/assets/'
PL=[('mercury',4879,'MERCURIO'),('venus_atmosphere',12104,'VENUS'),('mars',6779,'MARTE'),('jupiter',139822,'JÚPITER'),('saturn',116464,'SATURNO'),('uranus',50724,'URANO'),('neptune',49244,'NEPTUNO')]
EV=['mercurio','venus','marte','jupiter','saturno','urano','neptuno']
GM,GA,RT,RL=376292.,396500.,6371.,1737.
LD2=np.array([-.55,-.30,.78]); 
def init():
    G['moon']=moon_disc(); G['stars']=cv2.resize(rd('ns.jpg'),(3840,1920)); G['earth']=rd('e_earth_atmos_2048.jpg')
    c=cv2.imread(A+'e_earth_clouds_1024.png',-1).astype(F32)[...,3]/255; G['cl']=(np.clip(cv2.resize(c,(2048,1024))-.12,0,1)**1.15)[...,None]
    G['pl']={p[0]:rd(f'p_{p[0]}.jpg') for p in PL}
Y0=[];y=0.
for p in PL: Y0.append(y+p[1]/2); y+=p[1]
def cam(t,e):
    # (km en el centro de la pantalla, px por km)
    full=(GM/2+14000,1130/GM); fa=(GA/2+12000,1130/GA)
    K=[(0,(130000,.0042)),(e['meter']-.1,(150000,.0040)),(e['meter']+.75,full),(e['mercurio']-.25,(12000,.0165)),(e['marte']+.75,(14000,.0150)),(e['jupiter']+.35,(GM/2+14000,.0030)),(e['saturno'],full),(e['nocabe']-.35,full),(e['nocabe']+.15,(372500,.026)),(e['pero']-.1,(373500,.029)),(e['pero']+.8,full),(e['aleja']+.1,full),(e['aleja']+1.2,fa),(99,fa)]
    for (a,u),(b,v) in zip(K,K[1:]):
        if a<=t<b: k=float(ss(a,b,t)); return u[0]+(v[0]-u[0])*k,math.exp(math.log(u[1])+(math.log(v[1])-math.log(u[1]))*k)
def scene2(t,T):
    e=T['ev']; c,s=cam(t,e); Y=lambda km:760+(km-c)*s
    im=G['stars'][:,int(600+t*9):int(600+t*9)+W]*.75
    neb=G.setdefault('neb',np.exp(-((np.mgrid[0:H,0:W][1]-540)/420.)**2)[...,None].astype(F32)); im+=neb*np.array([.055,.03,.018],F32)
    gap=GM+(GA-GM)*float(ss(e['aleja']-.05,e['aleja']+1.15,t))
    # vacio entre los dos mundos
    y0,y1=Y(0),Y(gap)
    if t>e['meter']+.3:
        for q in range(int(max(y0,-20)),int(min(y1,H)),26): im[max(q,0):max(q+10,0),538:542]+=.16
    def ball(tex,R,yy,x=540,lon=0,cl=None):
        if yy+R<-5 or yy-R>H+5 or x+R<-5 or x-R>W+5: return
        if R<1500: q,a=sphere(tex,max(R,1.5),lon,.12,LD2,cl); paste(im,q,a,x,yy)
    ball(G['earth'],RT*s,Y(-RT),lon=2.2+t*.06,cl=G['cl'])
    for i,(p,D,_) in enumerate(PL):
        t0=e[EV[i]]; sg=1 if i%2 else -1
        if t<e['meter']+.8: k=1-float(ss(e['meter']-.15+i*.03,e['meter']+.55+i*.03,t)); x=540+sg*(1-k)*1500
        else:
            u=np.clip((t-t0+.30)/.55,0,1); k=1-(1-u)**3; x=540+sg*(1-k)*(700+D*s)
            if u<=0: continue
        yy=Y(Y0[i]); off=0
        if i==6 and t>=e['meter']+.8: # no cabe hasta que la Luna se aleja
            ov=max(0,y-gap)
        ball(G['pl'][p],D*s/2,yy,x,lon=1+t*(.30 if i in(3,4) else .18)+i)
    n=max(int(2*RL*s),4)
    if -n<Y(gap)<H+n:
        m=small(n) if n<1900 else G['moon']; yl=Y(gap+RL); al=float(ss(.0,.25,t-e['meter']-.4)) if t>e['meter'] else 0
        if al>0: ov=cv2.circle(np.zeros((H,W),np.uint8),(540,int(yl)),int(RL*s+9),255,3,cv2.LINE_AA).astype(F32)[...,None]/255*.85*al; im=im*(1-ov)+ov*np.array([.2,.82,1.],F32)
        paste(im,np.clip(m[...,:3]*1.15,0,1),m[...,3:4],540,yl)
    j=t-e['nocabe']
    if 0<=j<.7: im=im+np.array([.05,.06,.55],F32)*(1-j/.7)*.8; k=16*(1-j/.7); im=cv2.warpAffine(im.astype(F32),np.array([[1,0,k*math.sin(t*83)],[0,1,k*math.cos(t*67)]],F32),(W,H),borderMode=cv2.BORDER_REFLECT)
    j=t-e['caben']
    if 0<=j<.8: im=im+np.array([.20,.50,.12],F32)*(1-j/.8)*.6
    return im
def layer(t,T):
    e=T['ev']; L=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(L); c,s=cam(t,e); Yk=lambda km:760+(km-c)*s
    lab,col=('PRÓXIMO VÍDEO',(255,205,60)) if t>=e['fin'] else ('CÁLCULO REAL · A ESCALA',(70,220,120))
    f=font(30,700); w=d.textlength(lab,font=f); x=(W-w)/2; y_=118
    d.rounded_rectangle((x-52,y_-27,x+w+26,y_+27),27,fill=(10,16,28,200)); d.ellipse((x-32,y_-9,x-14,y_+9),fill=col); d.text((x,y_),lab,font=f,fill='white',anchor='lm')
    def tag(yy,a,b,xx,al=255,anc='lm',colr=(255,255,255)):
        if 170<yy<1500: d.text((xx,yy-(18 if b else 0)),a,font=font(40),fill=colr+(al,),anchor=anc,stroke_width=5,stroke_fill=(0,0,0,min(al,220))); b and d.text((xx,yy+24),b,font=font(30,600),fill=(205,215,230,al),anchor=anc,stroke_width=4,stroke_fill=(0,0,0,min(al,220)))
    if t>e['meter']+.4 and t<e['mercurio']-.2:
        k=float(ss(e['meter']+.4,e['meter']+.9,t)); v=int(376292*k); tag(740,f'{v:,} km'.replace(',','.'),'de hueco, de media',580)
    if t>e['meter']+.5:
        g=GM+(GA-GM)*float(ss(e['aleja']-.05,e['aleja']+1.15,t))
        if s<.006: tag(Yk(-RT),'TIERRA','',510,anc='rm'); tag(Yk(g+RL),'LUNA','',510,anc='rm')
        elif s>.0095: tag(Yk(-RT),'TIERRA','',540+RT*s+28); s>.02 and tag(Yk(g+RL),'LUNA','',540+RL*s+30)
    for i,(p,D,n) in enumerate(PL):
        t0=e[EV[i]]; a=int(255*float(ss(t0+.12,t0+.32,t)))
        if a<=0: continue
        nxt=e[EV[i+1]] if i<6 else e['nocabe']
        if i<3 and t<e['jupiter']-.1: tag(Yk(Y0[i]),n,f'{D:,} km'.replace(',','.'),540+D*s/2+28,a)
        if i>=3 and t<nxt+.1: tag(Yk(Y0[i]),n,f'{D:,} km'.replace(',','.'),540+D*s/2+26 if i>4 else 540,a,'lm' if i>4 else 'mm')
    if e['jupiter']+.2<t<e['nocabe']-.2:
        used=sum(p[1]*float(ss(e[EV[i]]-.1,e[EV[i]]+.5,t)) for i,p in enumerate(PL)); q=max(0,100-used/GM*100)
        d.text((95,760),f'{q:.0f}%',font=font(84),fill=(255,210,50),anchor='lm',stroke_width=7,stroke_fill=(0,0,0,220)); d.text((97,820),'libre',font=font(36,700),fill='white',anchor='lm',stroke_width=5,stroke_fill=(0,0,0,220))
    if e['nocabe']<=t<e['pero']+.1:
        k=1+.35*(1-float(ss(0,.18,t-e['nocabe']))); d.text((540,300),'NO CABE',font=font(int(118*k)),fill=(255,70,60),anchor='mm',stroke_width=10,stroke_fill=(0,0,0,235)); d.text((540,395),'faltan 3.724 km',font=font(46,700),fill='white',anchor='mm',stroke_width=6,stroke_fill=(0,0,0,220))
    if t>=e['caben']:
        k=1+.35*(1-float(ss(0,.18,t-e['caben']))); d.text((210,700),'¡SÍ!',font=font(int(130*k)),fill=(80,230,120),anchor='mm',stroke_width=10,stroke_fill=(0,0,0,235))
    elif t>=e['aleja']+.2: d.text((95,700),'La Luna',font=font(38,700),fill='white',anchor='lm',stroke_width=5,stroke_fill=(0,0,0,220)); d.text((95,748),'se aleja',font=font(38,700),fill='white',anchor='lm',stroke_width=5,stroke_fill=(0,0,0,220))
    for cp in T['caps']:
        if cp['a']<=t<cp['b']:
            ws=cp['w']; sz=80; full=' '.join(x[0] for x in ws)
            while d.textlength(full,font=font(sz))>900: sz-=4
            f=font(int(sz*(1+.10*(1-float(ss(0,.10,t-cp['a'])))))); x=(W-d.textlength(full,font=f))/2
            for wd,wa,wb in ws: d.text((x,1475),wd,font=f,fill=(255,210,50) if wa<=t<wb else 'white',anchor='lm',stroke_width=9,stroke_fill=(0,0,0,235)); x+=d.textlength(wd+' ',font=f)
    return np.asarray(L).astype(F32)/255
def frame(t,T):
    im=np.clip(scene2(t,T),0,1); L=layer(t,T); al=L[...,3:4]; im=im*(1-al)+L[...,2::-1]*al
    n=np.random.default_rng(int(t*1000)).standard_normal((H//2,W//2)).astype(F32); im=im+cv2.resize(n,(W,H))[...,None]*.007
    return (np.clip(im,0,1)*255+.5).astype(np.uint8)
def part(a):
    f0,f1,T,out=a; init(); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-threads','1',out],stdin=subprocess.PIPE)
    for f in range(f0,f1): p.stdin.write(frame(f/FPS,T).tobytes())
    p.stdin.close(); p.wait(); return out
if __name__=='__main__':
    T=json.load(open(sys.argv[1]))
    if sys.argv[2]=='--still':
        init(); fr=[cv2.resize(frame(float(x),T),(360,640),interpolation=cv2.INTER_AREA) for x in sys.argv[3:]]
        while len(fr)%6: fr.append(np.zeros_like(fr[0]))
        cv2.imwrite(A2+'still.jpg',np.vstack([np.hstack(fr[i:i+6]) for i in range(0,len(fr),6)]))
    else:
        n=int(T['cuts'][-1]*FPS); e=[n*i//12 for i in range(13)]
        fs=Pool(4,maxtasksperchild=1).map(part,[(e[i],e[i+1],T,f'{A2}part{i:02d}.mp4') for i in range(12)],chunksize=1)
        open(A2+'parts.txt','w').write(''.join(f"file '{f}'\n" for f in fs))
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',A2+'parts.txt','-i',A2+'mix.wav','-c:v','copy','-af','volume=2dB','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',sys.argv[2]],check=True)
