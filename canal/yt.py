"""Cliente de YouTube para Mundo Imposible AI (solo biblioteca estandar).
El id y el secreto del cliente los anade el proxy del entorno (cabecera Basic en oauth2.googleapis.com);
aqui solo se lee YT_REFRESH_TOKEN. Nunca se imprimen credenciales.
  yt.py canal | videos | stats 28 | comentarios | responder ID "texto" | subir ficha.json [--ensayo]
"""
import json,os,sys,urllib.request,urllib.parse,urllib.error,datetime as dt
API='https://www.googleapis.com/youtube/v3/'; UP='https://www.googleapis.com/upload/youtube/v3/'; AN='https://youtubeanalytics.googleapis.com/v2/reports'
CANAL='UCLgrlnYSORIpqxQgW4HgEqw'
def http(u,data=None,h=None,m=None):
    try: return urllib.request.urlopen(urllib.request.Request(u,data=data,headers=h or {},method=m),timeout=600)
    except urllib.error.HTTPError as e: sys.exit(f'ERROR {e.code} en {u.split("?")[0]}: {e.read().decode(errors="replace")[:500]}')
_t=None
def tok():
    global _t
    if not _t:
        r=os.environ.get('YT_REFRESH_TOKEN') or sys.exit('Falta YT_REFRESH_TOKEN en el entorno')
        _t=json.load(http('https://oauth2.googleapis.com/token',urllib.parse.urlencode({'grant_type':'refresh_token','refresh_token':r}).encode()))['access_token']
    return {'Authorization':'Bearer '+_t}
def get(u,**q): return json.load(http(u+'?'+urllib.parse.urlencode(q),h=tok()))
def post(u,body,m='POST',**q): return json.load(http(u+'?'+urllib.parse.urlencode(q),json.dumps(body).encode(),{**tok(),'Content-Type':'application/json'},m))
def canal():
    c=get(API+'channels',part='snippet,statistics,contentDetails',mine='true').get('items',[])
    if not c or c[0]['id']!=CANAL: sys.exit(f'El permiso no es del canal esperado: {[x["snippet"]["title"] for x in c]}')
    return c[0]
def videos():
    p=canal()['contentDetails']['relatedPlaylists']['uploads']; ids=[];t=''
    while True:
        r=get(API+'playlistItems',part='contentDetails',playlistId=p,maxResults=50,**({'pageToken':t} if t else {})); ids+=[i['contentDetails']['videoId'] for i in r['items']]; t=r.get('nextPageToken')
        if not t: break
    return [v for i in range(0,len(ids),50) for v in get(API+'videos',part='snippet,statistics,status',id=','.join(ids[i:i+50]))['items']]
def stats(d):
    f=dt.date.today(); return get(AN,ids='channel==MINE',startDate=f-dt.timedelta(d),endDate=f,dimensions='video',sort='-views',maxResults=50,metrics='views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,likes,comments,shares,subscribersGained')
def comentarios():
    o=[]
    for c in get(API+'commentThreads',part='snippet,replies',allThreadsRelatedToChannelId=CANAL,maxResults=50,order='time').get('items',[]):
        s=c['snippet']['topLevelComment']['snippet']; mio=any(r['snippet'].get('authorChannelId',{}).get('value')==CANAL for r in c.get('replies',{}).get('comments',[]))
        if s.get('authorChannelId',{}).get('value')!=CANAL and not mio: o.append({'id':c['id'],'video':s.get('videoId'),'texto':s['textOriginal'],'likes':s['likeCount']})
    return o
def ficha(f):
    x=json.load(open(f)); e=[]
    p=os.path.join(os.path.dirname(os.path.abspath(f)),x.get('video',''))
    if not os.path.isfile(p): e.append('no existe el video')
    if not 0<len(x.get('titulo',''))<=100: e.append('titulo vacio o de mas de 100 caracteres')
    if len(x.get('descripcion','').encode())>5000: e.append('descripcion demasiado larga')
    if x.get('licencias_ok') is not True: e.append('licencias sin confirmar (licencias_ok)')
    if x.get('publicar') and dt.datetime.fromisoformat(x['publicar'].replace('Z','+00:00'))<=dt.datetime.now(dt.timezone.utc): e.append('la hora de publicacion ya ha pasado')
    if e: sys.exit('NO SE SUBE: '+'; '.join(e))
    s={'privacyStatus':'private' if x.get('publicar') else x.get('privacidad','private'),'selfDeclaredMadeForKids':False,'containsSyntheticMedia':x.get('sintetico',True)}
    if x.get('publicar'): s['publishAt']=x['publicar']
    return p,{'snippet':{'title':x['titulo'],'description':x['descripcion'],'tags':x.get('etiquetas',[]),'categoryId':'28','defaultLanguage':'es','defaultAudioLanguage':'es'},'status':s}
def subir(f,ensayo):
    p,b=ficha(f)
    if ensayo: return {'ensayo':True,'bytes':os.path.getsize(p),**b}
    canal(); t=json.dumps(b).encode()
    if any(v['snippet']['title']==b['snippet']['title'] for v in videos()): sys.exit('NO SE SUBE: ya hay un video con ese titulo')
    r=http(UP+'videos?uploadType=resumable&part=snippet,status',t,{**tok(),'Content-Type':'application/json','X-Upload-Content-Type':'video/mp4','X-Upload-Content-Length':str(os.path.getsize(p))})
    with open(p,'rb') as fh: v=json.load(http(r.headers['Location'],fh.read(),{**tok(),'Content-Type':'video/mp4'},'PUT'))
    return {'id':v['id'],'estado':v['status']}
if __name__=='__main__':
    a=sys.argv[1:] or sys.exit(__doc__); c=a[0]
    r={'canal':canal,'videos':videos,'comentarios':comentarios}[c]() if c in('canal','videos','comentarios') else stats(int(a[1])) if c=='stats' else post(API+'comments',{'snippet':{'parentId':a[1],'textOriginal':a[2]}},part='snippet') if c=='responder' else subir(a[1],'--ensayo' in a) if c=='subir' else sys.exit(__doc__)
    print(json.dumps(r,ensure_ascii=False,indent=1))
