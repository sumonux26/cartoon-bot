"""Scene pictures for the story videos. Free image services only; each needs its own (free) key in the repo secrets:
  Cloudflare Workers AI : CF_ACCOUNT_ID + CF_API_TOKEN   (free daily allowance, no card)
  Together AI           : TOGETHER_API_KEY               (free FLUX.1 schnell endpoint)
Raises ImagesUnavailable when no service is set up or the free allowance is used up -> the pipeline stops and resumes on a later run."""
import os, io, base64, time, requests
from PIL import Image

class ImagesUnavailable(Exception):
    pass

STYLE = (' Style: hand-painted 2D animated-film background, semi-realistic graphic-novel illustration, realistic proportions, clean shapes with soft painterly texture, '
         'cinematic moody lighting, strong depth, muted teal and amber palette, eerie mystery atmosphere. Wide 16:9 composition. People only from behind or as dark silhouettes, no visible faces. '
         'Not a photograph, not 3D. No text, no lettering, no watermark, no logo.')
CF_MODELS = os.environ.get('CF_IMAGE_MODELS', '@cf/black-forest-labs/flux-2-klein-4b,@cf/black-forest-labs/flux-1-schnell').split(',')
_dead = set()

def enabled():
    return bool((os.environ.get('CF_ACCOUNT_ID') and os.environ.get('CF_API_TOKEN')) or os.environ.get('TOGETHER_API_KEY'))

def _save(data, out):
    im = Image.open(io.BytesIO(data)).convert('RGB')
    if min(im.size) < 400: raise RuntimeError('picture too small: %s' % (im.size,))
    im.save(out, quality=92)

def _image_bytes(r):
    if r.headers.get('content-type', '').startswith('image/'): return r.content
    js = r.json(); res = js.get('result', js)
    b64 = res.get('image') if isinstance(res, dict) else None
    if not b64 and isinstance(res, dict) and res.get('images'): b64 = res['images'][0]
    if not b64: raise RuntimeError('no image in reply: ' + str(js)[:200])
    return base64.b64decode(b64.split(',')[-1])

def _cloudflare(prompt, out, seed):
    acc, tok = os.environ['CF_ACCOUNT_ID'], os.environ['CF_API_TOKEN']
    last = None
    for m in CF_MODELS:
        m = m.strip()
        if not m or m in _dead: continue
        url = f'https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{m}'; h = {'Authorization': f'Bearer {tok}'}
        for attempt in range(3):
            try:
                if 'flux-2' in m:   # FLUX.2 models take multipart form data and a size
                    r = requests.post(url, headers=h, files={'prompt': (None, prompt), 'width': (None, '1344'), 'height': (None, '768'), 'seed': (None, str(seed))}, timeout=180)
                else:               # FLUX.1 schnell: JSON, square picture (cropped to 16:9 by the renderer)
                    r = requests.post(url, headers=h, json={'prompt': prompt[:2000], 'steps': 6, 'seed': seed}, timeout=180)
            except requests.RequestException as e:
                last = e; time.sleep(5 * (attempt + 1)); continue
            if r.status_code == 200:
                try: _save(_image_bytes(r), out); return m
                except Exception as e: last = e; break
            txt = r.text[:300]; last = RuntimeError(f'{m}: {r.status_code} {txt}')
            if r.status_code == 429 or 'neuron' in txt.lower() or 'quota' in txt.lower() or 'limit' in txt.lower() or r.status_code in (400, 401, 403, 404):
                _dead.add(m); break
            time.sleep(8 * (attempt + 1))
    raise ImagesUnavailable(f'Cloudflare: {last}')

def _together(prompt, out, seed):
    r = requests.post('https://api.together.xyz/v1/images/generations', headers={'Authorization': 'Bearer ' + os.environ['TOGETHER_API_KEY']}, timeout=180,
                      json={'model': 'black-forest-labs/FLUX.1-schnell-Free', 'prompt': prompt[:2000], 'width': 1344, 'height': 768, 'steps': 4, 'n': 1, 'seed': seed, 'response_format': 'b64_json'})
    if r.status_code != 200: raise ImagesUnavailable(f'Together: {r.status_code} {r.text[:300]}')
    _save(base64.b64decode(r.json()['data'][0]['b64_json']), out); return 'together-flux-schnell'

def make(prompt, out, seed=1):
    """one picture for one scene -> saved as a JPEG at `out`; returns the name of the model that drew it"""
    full = prompt.strip().rstrip('.') + '.' + STYLE
    errs = []
    if os.environ.get('CF_ACCOUNT_ID') and os.environ.get('CF_API_TOKEN'):
        try: return _cloudflare(full, out, seed)
        except ImagesUnavailable as e: errs.append(str(e))
    if os.environ.get('TOGETHER_API_KEY'):
        try: return _together(full, out, seed)
        except ImagesUnavailable as e: errs.append(str(e))
    raise ImagesUnavailable('; '.join(errs) or 'no picture service is set up (add CF_ACCOUNT_ID + CF_API_TOKEN to the repo secrets)')
