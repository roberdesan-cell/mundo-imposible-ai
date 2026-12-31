"""Voz de ElevenLabs («El Faraon 3»), misma salida que voz.py: python3 motor/voz11.py shorts/NNN-nombre [línea ...]
La clave no está aquí: la añade el entorno de Claude a las peticiones a api.elevenlabs.io. Gasta 1 crédito por letra."""
import sys,json,subprocess,urllib.request
D=sys.argv[1]; L=[l.strip() for l in open(D+'/voz.txt',encoding='utf8') if l.strip()]; Q=[int(x) for x in sys.argv[2:]] or range(len(L))
V='w495jEjc73YEWOkc3VLu'
for i in Q:
    b=json.dumps({'text':L[i],'model_id':'eleven_multilingual_v2','previous_text':' '.join(L[:i]) or None,'next_text':' '.join(L[i+1:]) or None}).encode()
    r=urllib.request.Request(f'https://api.elevenlabs.io/v1/text-to-speech/{V}?output_format=mp3_44100_128',b,{'Content-Type':'application/json'})
    try: a=urllib.request.urlopen(r,timeout=60).read()
    except urllib.error.HTTPError as e: sys.exit(f'{i} HTTP {e.code} {e.read()[:300]}')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i','-','-ac','1','-ar','24000',f'{D}/assets/cb{i}.wav'],input=a,check=True); print(i,len(a),flush=True)
print('FIN')
