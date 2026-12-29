"""Gemini API (free tier only): episode script writing + text-to-speech.
Raises QuotaExhausted when every free model is out of quota, so the pipeline can stop and resume on the next run."""
import os, json, time, base64, re, random
import requests

API = 'https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent'
TEXT_MODELS = os.environ.get('GEMINI_TEXT_MODELS', 'gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash,gemini-2.5-flash,gemini-3.1-flash-lite,gemini-2.5-flash-lite').split(',')
TTS_MODELS = os.environ.get('GEMINI_TTS_MODELS', 'gemini-3.8-flash-tts,gemini-3.8-flash-lite-tts,gemini-3.1-flash-tts-preview,gemini-2.5-flash-preview-tts').split(',')

class QuotaExhausted(Exception):
    pass

_dead = set()  # models that hit quota / don't exist in this run
_dead_search = set()  # same, for Google-Search-grounded calls (separate quota: must not block normal script writing)

def _key():
    k = os.environ.get('GEMINI_API_KEY')
    if not k: raise RuntimeError('GEMINI_API_KEY missing')
    return k

def _post(model, body, timeout=180, dead=None, patient=True):
    """returns json or raises; marks model dead (in `dead`) on 429/404"""
    dead = _dead if dead is None else dead
    for attempt in range(4):
        try:
            r = requests.post(API.format(m=model), params={'key': _key()}, json=body, timeout=timeout)
        except requests.RequestException as e:
            time.sleep(5 * (attempt + 1)); continue
        if r.status_code == 200:
            return r.json()
        txt = r.text[:400]
        if r.status_code == 429:
            # per-minute limit -> wait as long as the service asks; per-day limit -> model dead until the daily reset
            ids, wait = [], 35.0
            try:
                for d in r.json().get('error', {}).get('details', []):
                    ids += [str(v.get('quotaId', '')) for v in d.get('violations', [])]
                    if 'retryDelay' in d: wait = float(str(d['retryDelay']).rstrip('s'))
            except Exception: pass
            day = any('PerDay' in i for i in ids) or 'PerDay' in r.text or 'per day' in r.text.lower() or 'daily' in r.text.lower()
            txt = re.sub(r'\s+', ' ', txt)[:230] + ' | quota: ' + (','.join(ids) or '?') + (' PerDay' if day else '') + ' | retry in %.0f s' % wait
            if not patient or day or attempt >= 2 or wait > 90:
                dead.add(model); raise QuotaExhausted(f'{model}: {txt}')
            time.sleep(min(wait + 3, 75)); continue
        if r.status_code in (404, 403) or (r.status_code == 400 and ('not found' in txt.lower() or 'not supported' in txt.lower())):
            dead.add(model); raise LookupError(f'{model}: {r.status_code} {txt}')
        if r.status_code >= 500:
            time.sleep(10 * (attempt + 1)); continue
        raise RuntimeError(f'{model}: {r.status_code} {txt}')
    raise RuntimeError(f'{model}: repeated failures')

def _try_models(models, body_fn, dead=None, patient=True, timeout=180):
    dead = _dead if dead is None else dead
    errs = []
    for m in models:
        m = m.strip()
        if not m or m in dead: continue
        try:
            return m, _post(m, body_fn(m), timeout=timeout, dead=dead, patient=patient)
        except (QuotaExhausted, LookupError) as e:
            errs.append(re.sub(r'\s+', ' ', str(e))[:170]); continue
    raise QuotaExhausted('all models exhausted: ' + ' || '.join(errs)[:900])

# ------------------------------------------------------------------ script
CHAR_BIBLE = """
চরিত্র (সবসময় এই তিনজন, ঢাকায় একসাথে মেসে থাকে, ভালো বন্ধু):
- bhola (ভোলা): সবুজ ব্যাঙ, লুঙ্গি-শার্ট, কাঁধে লাল গামছা, গোল চশমা, হাতে সবসময় স্মার্টফোন। সরল, বোকা-সোকা, সহজে সব বিশ্বাস করে, ভয় পেলে অস্থির হয়, কিন্তু ভালো মনের। মজার মুদ্রাদোষ: খুশি হলে বলে "ঘ্যাঙর ঘ্যাং!"
- mini (মিনি): কমলা বিড়াল, সালোয়ার-কামিজ, গোলাপি ওড়না, হাতে চায়ের গ্লাস। ঠান্ডা মাথা, চালাক, যাচাই করে কথা বলে, সমস্যার সমাধান দেয়। একটু খুনসুটি করে।
- tommy (টমি): সাদা দেশি কুকুর, উল্টো ক্যাপ, লাল টি-শার্ট, কার্গো শর্টস। গরম মেজাজ, হুট করে রেগে যায় আর চিৎকার করে, পরে লজ্জা পায়। খেতে ভালোবাসে।
"""
LOC_BIBLE = """
লোকেশন (শুধু এগুলো ব্যবহার করবে): tea_stall (মামার চায়ের দোকান, রাস্তার পাশে), mess_room (তাদের মেসের ঘর), bazaar (কাঁচাবাজার), atm_booth (রাস্তার পাশে ব্যাংকের এটিএম বুথ), rooftop (মেসের ছাদ, সন্ধ্যা)।
"""
RULES = """
নিয়ম:
- ভাষা: ঢাকার চলিত, স্বাভাবিক, মজার বাংলা। ছোট ছোট সংলাপ, প্রতিটা সংলাপ সর্বোচ্চ ১২০ অক্ষর।
- গল্প: সত্যিকারের বাংলাদেশি জীবনের সমস্যা নিয়ে শিক্ষামূলক কমেডি। ভোলা সাধারণত ভুল করে/ফাঁদে পড়ে, টমি রেগে যায়, মিনি যাচাই করে সমাধান দেয়। শেষে একটা পরিষ্কার শিক্ষা।
- কোনো বাস্তব ব্যক্তি, রাজনৈতিক দল, ধর্মীয় বিতর্ক, আসল ব্র্যান্ড/ব্যাংকের নাম, ফোন নম্বর বা লিংক ব্যবহার করবে না। কাউকে অপমান করবে না।
- মোট ৩ থেকে ৪টি দৃশ্য, ভিন্ন ভিন্ন লোকেশনে (গল্পের প্রয়োজনে)। মোট ৩২ থেকে ৩৮টি সংলাপ (ভিডিও প্রায় ৩ মিনিট)। ছোট, মজার, দ্রুত গতির সংলাপ।
- প্রতিটি দৃশ্যে present = যারা শুরু থেকেই আছে; enter = যারা হেঁটে ঢুকবে (শুধু bhola বা tommy হেঁটে ঢুকতে পারে)। কথা বলা প্রত্যেকে present বা enter এ থাকবে।
- order = বাম থেকে ডানে দাঁড়ানোর ক্রম।
- emotion অবশ্যই এর একটি: calm, happy, laugh, surprised, panic, angry, sad, confused
- action চরিত্র অনুযায়ী অবশ্যই এর একটি:
  bhola: none, explain, point, phone, scratch, shrug, wave, facepalm, call, cheer, jump
  mini: none, explain, stop, show_phone, sip, point, jump
  tommy: none, explain, angry, shrug, point, relief, cheer, facepalm, head_hold, what, cross, jump
  (wave = হাত নাড়া, facepalm = কপালে হাত, call = ফোন কানে, cheer = দুই হাত তুলে খুশি, jump = লাফ, head_hold = মাথায় দুই হাত, what = "কী?!" ভঙ্গি, cross = হাত ভাঁজ)
- একই action বারবার না দিয়ে সংলাপের সাথে মিলিয়ে বৈচিত্র্য রাখো; সব লাইনে action লাগবে না, মাঝে মাঝে none দাও।
- হুক: প্রথম দৃশ্যের প্রথম ১-২টি সংলাপেই চমক/মজার প্রশ্ন/ঝামেলা দিয়ে শুরু করবে, যাতে দর্শক প্রথম ৩ সেকেন্ডে আটকে যায় (ভূমিকা বা সালাম দিয়ে শুরু নয়)।
- শিরোনাম: কৌতূহল জাগানো, চমক বা প্রশ্নসহ (যেমন "ভোলা কি এবার ধরা খাবে?!"), কিন্তু মিথ্যা বা বিভ্রান্তিকর না।
- en = প্রতিটি সংলাপের স্বাভাবিক ইংরেজি অনুবাদ (সাবটাইটেলের জন্য)।
- short_scene = যে দৃশ্যটা আলাদা করে ৬০ সেকেন্ডের কম YouTube Shorts / Reel হিসেবে সবচেয়ে মজার ও বোধগম্য (০ থেকে গোনা)। সেই দৃশ্যে সর্বোচ্চ ৮টি সংলাপ রাখো।
"""
SCHEMA = """
শুধু এই JSON দাও:
{"title": "ভিডিওর শিরোনাম (আকর্ষণীয়, ৬০ অক্ষরের মধ্যে)",
 "short_title": "শর্টসের শিরোনাম",
 "short_titles": ["এই পর্ব থেকে বানানো ৬টি আলাদা শর্টসের জন্য ৬টি আলাদা কৌতূহল জাগানো শিরোনাম"],
 "thumb_text": "থাম্বনেইলে বড় করে লেখা ২-৪ শব্দ",
 "lesson": "শেষ কার্ডের শিক্ষা, এক লাইনে",
 "description": "ইউটিউব/ফেসবুক বিবরণ, ২-৪ লাইন, শেষে ৫টি বাংলা/ইংরেজি হ্যাশট্যাগ",
 "tags": ["৮-১২টি ট্যাগ"],
 "title_en": "English title (catchy, under 70 chars)",
 "description_en": "English description, 2-3 lines, end with 5 hashtags",
 "comment_q": "দর্শকদের জন্য একটা মজার প্রশ্ন যাতে তারা কমেন্ট করে (যেমন: তোমার সাথে কখনো এমন হয়েছে?)",
 "short_scene": 0,
 "scenes": [{"location": "tea_stall", "present": ["mini","tommy"], "enter": ["bhola"], "order": ["bhola","mini","tommy"],
   "lines": [{"who": "bhola", "text": "সংলাপ", "en": "English line", "emotion": "panic", "action": "phone"}]}]}
"""

TRAVEL = {
    'cox_bazar': 'কক্সবাজার সমুদ্রসৈকত (বিশ্বের দীর্ঘতম প্রাকৃতিক সমুদ্রসৈকত, প্রায় ১২০ কিমি)',
    'saint_martin': 'সেন্টমার্টিন দ্বীপ (বাংলাদেশের একমাত্র প্রবাল দ্বীপ, পরিবেশ রক্ষার নিয়ম)',
    'sajek': 'সাজেক ভ্যালি, রাঙামাটি (মেঘের রাজ্য, পাহাড়ি মানুষের সংস্কৃতিকে সম্মান)',
    'srimangal': 'শ্রীমঙ্গল, মৌলভীবাজার (চায়ের রাজধানী, চা-বাগান, সাত রঙের চা)',
    'sundarbans': 'সুন্দরবন (বিশ্বের সবচেয়ে বড় ম্যানগ্রোভ বন, রয়েল বেঙ্গল টাইগার, ইউনেস্কো ঐতিহ্য)',
    'old_dhaka': 'পুরান ঢাকা (৪০০ বছরের ইতিহাস, লালবাগ কেল্লা, আহসান মঞ্জিল, বাকরখানি, রিকশা আর্ট)',
    'ratargul': 'রাতারগুল জলাবন, সিলেট (দেশের একমাত্র মিঠাপানির জলাবন, নৌকায় ঘোরা)',
    'paharpur': 'পাহাড়পুর বৌদ্ধবিহার, নওগাঁ (প্রায় ১২০০ বছরের পুরোনো, ইউনেস্কো বিশ্ব ঐতিহ্য)',
}
TRAVEL_RULES = """
এটা "ভোলার ভ্রমণ ভ্লগ" পর্ব: তিন বন্ধু ঘুরতে গেছে, ভোলা ফোনে ভ্লগ করছে (দর্শকদের সাথে সরাসরি কথা বলে: "হ্যালো বন্ধুরা!"),
মিনি জায়গার ইতিহাস ও সঠিক তথ্য বলে, টমি খাবার আর ঝামেলা নিয়ে মজা করে।
শেখার বিষয়: জায়গার ইতিহাস/বিশেষত্ব (শুধু নিশ্চিত সঠিক তথ্য, সংখ্যা নিয়ে সন্দেহ থাকলে বলবে না), যাওয়ার উপায়/খরচ নিয়ে সাধারণ পরামর্শ,
নিরাপত্তা, স্থানীয় খাবার, আর পরিবেশ পরিষ্কার রাখা (প্লাস্টিক না ফেলা)। মজার ঘটনা থাকবে, শেষে একটা শিক্ষা।
সব দৃশ্যের location হবে শুধু: {loc} (একই জায়গায় ভিন্ন ভিন্ন মুহূর্ত)।
"""

def write_episode(topic, recent_titles, travel=None):
    loc_part = LOC_BIBLE
    if travel:
        topic = 'ভ্রমণ ভ্লগ: ' + TRAVEL[travel]
        loc_part = TRAVEL_RULES.replace('{loc}', travel)
    prompt = (f"তুমি একটি জনপ্রিয় বাংলা কার্টুন সিরিজের লেখক। নতুন একটি পর্বের স্ক্রিপ্ট লেখো।\nবিষয়: {topic}\n"
              f"আগের পর্বগুলোর শিরোনাম (এগুলোর পুনরাবৃত্তি করবে না): {', '.join(recent_titles[-15:]) or 'নেই'}\n"
              + CHAR_BIBLE + loc_part + RULES + SCHEMA)
    body = lambda m: {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
                      'generationConfig': {'responseMimeType': 'application/json', 'temperature': 1.0}}
    m, js = _try_models(TEXT_MODELS, body)
    txt = ''.join(p.get('text', '') for p in js['candidates'][0]['content']['parts'])
    txt = re.sub(r'^```(json)?|```$', '', txt.strip(), flags=re.M)
    return json.loads(txt), m


# ------------------------------------------------------------------ fresh topic from the news (no politics)
POLITICS = ['রাজনীতি', 'নির্বাচন', 'সরকার', 'মন্ত্রী', 'প্রধানমন্ত্রী', 'রাষ্ট্রপতি', 'সংসদ', 'রাজনৈতিক দল', 'বিএনপি', 'আওয়ামী', 'জামায়াত',
            'যুদ্ধ', 'হামলা', 'নিহত', 'ধর্ম', 'আন্দোলন', 'হরতাল', 'ভোটের', 'election', 'politic', 'minister']

def news_topic(recent_titles):
    """ask Gemini (with Google Search) for one recent, light, non-political news item -> a one-line Bangla topic, or None"""
    prompt = ("গত ৭ দিনের বিশ্ব বা বাংলাদেশের খবর খুঁজে এমন একটি মজার বা শিক্ষণীয় খবর বেছে নাও যেটা নিয়ে "
              "তিন বন্ধুর (ব্যাঙ, বিড়াল, কুকুর) একটি হাসির ও শিক্ষামূলক কার্টুন পর্ব বানানো যায়। "
              "বিষয় হতে পারে: বিজ্ঞান, প্রযুক্তি, এআই, মহাকাশ, স্বাস্থ্য, পরিবেশ, আবহাওয়া, খেলাধুলার মজার ঘটনা, অদ্ভুত-মজার খবর, নতুন আবিষ্কার, দৈনন্দিন জীবনের দরকারি তথ্য। "
              "কঠোর নিষেধ: রাজনীতি, নির্বাচন, সরকার/দল/নেতা, যুদ্ধ, সহিংসতা, অপরাধের বিবরণ, ধর্ম, মৃত্যু বা দুর্ঘটনা — এসব একদম না। "
              f"এগুলোর সাথে মিলবে না: {', '.join(recent_titles[-15:]) or 'নেই'}। "
              "উত্তরে শুধু একটি লাইন বাংলায় লিখো: খবরটা কী আর পর্বে কী শেখানো হবে (৪০ শব্দের মধ্যে)। আর কিছু লিখবে না।")
    body = lambda m: {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}], 'tools': [{'google_search': {}}],
                      'generationConfig': {'temperature': 0.9}}
    try:
        m, js = _try_models(TEXT_MODELS, body, dead=_dead_search, patient=False)
        txt = ''.join(p.get('text', '') for p in js['candidates'][0]['content']['parts']).strip().splitlines()[0].strip(' *"')
    except Exception as e:
        print('news topic failed:', str(e)[:200]); return None
    if len(txt) < 15 or any(w.lower() in txt.lower() for w in POLITICS): return None
    return 'সাম্প্রতিক খবর থেকে (তথ্য সঠিক রাখবে, মজা করে বোঝাবে): ' + txt

# ------------------------------------------------------------------ TTS
VOICE_STYLE = {
    'bhola': 'a goofy, clumsy, lovable young cartoon frog from Dhaka; slightly high, nasal, excitable voice, talks fast, gets panicky',
    'mini': 'a clever, calm young cartoon cat woman from Dhaka; smooth, confident, warm, slightly teasing voice, unhurried',
    'tommy': 'a hot-tempered, loud young cartoon dog from Dhaka; rough, husky voice, shouts when angry, sighs with relief',
}
VOICES = {'bhola': ['Elio', 'Puck'], 'mini': ['Kira', 'Kore'], 'tommy': ['Mako', 'Fenrir']}
EMO_EN = {'calm': 'calmly', 'happy': 'happily', 'laugh': 'laughing', 'surprised': 'in surprise', 'panic': 'in a panic',
          'angry': 'angrily, shouting', 'sad': 'sadly', 'confused': 'confused'}

def _tts_body(who, lines, voice):
    parts = []
    for i, l in enumerate(lines):
        parts.append(l['text'])
    moods = ', '.join(f"line {i + 1} {EMO_EN.get(l.get('emotion', 'calm'), 'naturally')}" for i, l in enumerate(lines))
    text = ('Speak in natural colloquial Bangla as ' + VOICE_STYLE[who] + '. '
            'Read the following lines one after another, with a long silent pause of about two seconds between lines. '
            'Speak ' + moods + '. Read only the Bangla lines below.\n\n' + '\n\n'.join(parts))
    return {'contents': [{'role': 'user', 'parts': [{'text': text}]}],
            'generationConfig': {'responseModalities': ['AUDIO'],
                                 'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': voice}}}}}

_voice_ok = {}

def tts(who, lines):
    """returns (pcm_bytes s16le, sample_rate)"""
    voices = VOICES[who]
    last = None
    for m in TTS_MODELS:
        m = m.strip()
        if not m or m in _dead: continue
        for v in ([_voice_ok[(who, m)]] if (who, m) in _voice_ok else voices):
            try:
                js = _post(m, _tts_body(who, lines, v), timeout=300)
            except QuotaExhausted as e:
                last = e; break
            except LookupError as e:
                last = e; break
            except RuntimeError as e:
                last = e
                if 'voice' in str(e).lower(): continue
                break
            try:
                part = js['candidates'][0]['content']['parts'][0]['inlineData']
            except (KeyError, IndexError):
                last = RuntimeError('no audio'); continue
            rate = 24000
            mm = re.search(r'rate=(\d+)', part.get('mimeType', ''))
            if mm: rate = int(mm.group(1))
            _voice_ok[(who, m)] = v
            return base64.b64decode(part['data']), rate
    raise QuotaExhausted(f'TTS unavailable: {last}')
