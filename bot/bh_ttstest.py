"""One-off experiment: which way of asking makes the narrator deep and slow WITHOUT reading the instructions aloud.
Writes state/tts_test.json (letters per second of speech, median pitch) for each variant."""
import os, sys, json, time, base64, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gemini as G
TEXT = 'অন্ধকার ঘরে টর্চ হাতে দাঁড়িয়ে আছেন একজন পুলিশ অফিসার। তাঁর সামনে একটা চেয়ার।'
STYLE = 'Speak in natural Bangladeshi Bengali. A deep, grave male horror narrator. Low, hushed, suspenseful tone. Measured, unhurried pace with a clear pause after every sentence. Pronounce every word clearly.'
V = {
 'plain': {'t': TEXT},
 'transcript': {'t': '## Transcript:\n' + TEXT},
 'style_transcript': {'t': '## Style:\n' + STYLE + '\n\n## Transcript:\n' + TEXT},
 'style_instructions': {'t': '## Style instructions:\n' + STYLE + '\n\n## Transcript:\n' + TEXT},
 'director': {'t': "# AUDIO PROFILE: a deep-voiced Bangladeshi male narrator of true horror stories\n\n### DIRECTOR'S NOTES\nStyle: grave, low, hushed, suspenseful.\nPacing: measured and unhurried, a clear pause after every sentence.\nAccent: natural standard Bangladeshi Bengali.\n\n#### TRANSCRIPT\n" + TEXT},
 'system': {'t': TEXT, 'sys': STYLE},
 'system_transcript': {'t': '## Transcript:\n' + TEXT, 'sys': STYLE},
}
def f0(x, sr):
    fl, hop, out = int(sr * 0.04), int(sr * 0.02), []
    for i in range(0, len(x) - fl, hop):
        s = x[i:i + fl]
        if np.sqrt((s ** 2).mean()) < 0.03: continue
        s = s - s.mean(); a = np.correlate(s, s, 'full')[fl - 1:]; lo, hi = int(sr / 350), int(sr / 60); k = lo + int(np.argmax(a[lo:hi]))
        if a[0] > 0 and a[k] / a[0] > 0.5: out.append(sr / k)
    return float(np.median(out)) if out else 0.0
def speech(x, sr):
    f = int(sr * 0.01); e = np.array([np.sqrt(np.mean(x[i:i + f] ** 2)) for i in range(0, len(x) - f, f)]); return float((e > e.max() * 0.03).sum() * 0.01)
res = {}; model = [m.strip() for m in G.TTS_MODELS if m.strip()][0]; letters = len(TEXT.replace(' ', ''))
for name, v in V.items():
    body = {'contents': [{'role': 'user', 'parts': [{'text': v['t']}]}],
            'generationConfig': {'responseModalities': ['AUDIO'], 'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': 'Algenib'}}}}}
    if v.get('sys'): body['systemInstruction'] = {'parts': [{'text': v['sys']}]}
    try:
        js = G._post(model, body, timeout=300); part = js['candidates'][0]['content']['parts'][0]['inlineData']
        mm = re.search(r'rate=(\d+)', part.get('mimeType', '')); sr = int(mm.group(1)) if mm else 24000
        x = np.frombuffer(base64.b64decode(part['data']), '<i2').astype(np.float32) / 32768; sp = speech(x, sr)
        res[name] = {'dur': round(len(x) / sr, 1), 'speech': round(sp, 1), 'letters_per_s': round(letters / max(sp, 0.1), 1), 'f0': round(f0(x, sr))}
    except Exception as e:
        res[name] = {'error': str(e)[:200]}
    print(name, res[name], flush=True); time.sleep(9)
res['_model'] = model
os.makedirs('state', exist_ok=True); json.dump(res, open('state/tts_test.json', 'w'), indent=1)
