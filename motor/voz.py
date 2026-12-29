"""Genera la voz: una pista cbN.wav por línea de voz.txt. Uso: .venv-voz/bin/python motor/voz.py shorts/NNN-nombre [línea ...]"""
import sys,time,torch
torch.set_num_threads(4); torch.manual_seed(7)
from chatterbox.mtl_tts import ChatterboxMultilingualTTS as C
from scipy.io import wavfile
import os
M=os.path.dirname(os.path.abspath(__file__)); D=sys.argv[1]; os.makedirs(D+'/assets',exist_ok=True)
L=open(D+'/voz.txt').read().strip().split('\n'); K=[int(x) for x in sys.argv[2:]] or range(len(L))
t=time.time(); m=C.from_pretrained(device='cpu'); print('modelo cargado',round(time.time()-t),flush=True)
for i in K:
    a=m.generate(L[i],language_id='es',audio_prompt_path=M+'/assets/voz_referencia.flac',exaggeration=.6,cfg_weight=.4).squeeze().cpu().numpy()
    wavfile.write(f'{D}/assets/cb{i}.wav',m.sr,a); print(i,round(len(a)/m.sr,2),round(time.time()-t),flush=True)
print('FIN')
