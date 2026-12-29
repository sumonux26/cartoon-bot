"""Gemini (free tier) for the story channel: fact research (Google Search), the Bangla script, and the narrator's voice.
Uses the request helpers in gemini.py; raises gemini.QuotaExhausted when the free allowance is used up."""
import json, re, base64
import gemini as G

NARRATOR_VOICES = ['Algenib', 'Charon', 'Orus', 'Fenrir']          # deep male voices, first that works is kept
# Measured on gemini-3.8-flash-tts: instructions sent with the text are read aloud, EXCEPT in this layout (the one AI Studio uses):
# "## Style:\n<style>\n\n## Transcript:\n<text>"  -> only the transcript is spoken, in the asked style (deep, about 93 Hz).
# The wording of the style matters: this exact text was measured to be followed without being read aloud (pitch ~93 Hz, 14 letters/s).
# A longer, story-like style was spoken out loud by the narrator (4.7 letters/s), so the retries fall back to simpler ways of asking.
NARRATOR_STYLE = 'Speak in natural Bangladeshi Bengali. A deep, grave male horror narrator. Low, hushed, suspenseful tone. Measured, unhurried pace with a clear pause after every sentence. Pronounce every word clearly.'
def _ask(lines, variant=0):
    text = '\n\n'.join(l['text'] for l in lines)
    if variant == 0: return '## Style:\n' + NARRATOR_STYLE + '\n\n## Transcript:\n' + text
    if variant == 1: return '## Transcript:\n' + text
    return text
MOODS = ['calm', 'tense', 'shock', 'reveal', 'sad']; MOTIONS = ['in', 'out', 'left', 'right', 'up', 'down']
WEATHER = ['none', 'rain', 'fog', 'dust', 'snow']; FOCUS = ['left', 'center', 'right']
import bh_kit as KIT
SFX = ['knock', 'scrape', 'thud', 'impact', 'door', 'steps', 'heartbeat', 'whisper', 'clock', 'wind', 'thunder', 'bell', 'static', 'paper', 'water', 'growl', 'riser']

def _text(js):
    return ''.join(p.get('text', '') for p in js['candidates'][0]['content']['parts'])

def research(topic):
    """facts about one real case, found with Google Search. Returns plain text (English), or '' when search is not available."""
    prompt = ("Research this real, documented case for a careful documentary script: " + topic + "\n"
              "Use Google Search. Write a fact sheet in English, 250-400 words, as short bullet lines:\n"
              "- exact place, country, year(s) and dates\n- what was reported, in order, with who witnessed it (police, journalists, investigators, neighbours)\n"
              "- physical evidence, recordings, photos, official statements\n- the strangest single documented moment (good as an opening hook)\n"
              "- what sceptics and investigators concluded, any confession or natural explanation\n- what is still unexplained\n"
              "Mark anything that is only a claim or legend with the word CLAIM. Do not invent anything. If sources disagree, say so.\n"
              "Last line: 'SOURCES:' then 3-5 source names (publication or site names only, no links).")
    body = lambda m: {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}], 'tools': [{'google_search': {}}], 'generationConfig': {'temperature': 0.3}}
    try:
        m, js = G._try_models(G.TEXT_MODELS, body, dead=G._dead_search, patient=False)
        return _text(js).strip()
    except Exception as e:
        print('research failed (the script will use only well-known facts):', str(e)[:200]); return ''

RULES = """
তুমি "ভয়ের মানচিত্র" নামের একটি বাংলা ইউটিউব চ্যানেলের স্ক্রিপ্ট লেখক। চ্যানেলটি পৃথিবীর নানা দেশের সত্যিকারের, নথিভুক্ত রহস্যময় ও ভৌতিক ঘটনা বাংলাদেশের দর্শকদের জন্য সহজ বাংলায়, গল্পের মতো করে বলে। একজন পুরুষ বর্ণনাকারী পুরো গল্পটা বলে (কোনো সংলাপ-অভিনয় নেই)।

নিয়ম:
- ভাষা: বাংলাদেশের প্রমিত, সহজ, মুখের ভাষার কাছাকাছি বাংলা। ছোট ছোট বাক্য। কঠিন শব্দ, ইংরেজি শব্দের বাড়াবাড়ি নয়। বিদেশি নাম ও জায়গা বাংলা হরফে।
- তথ্য: শুধু নিচের "তথ্য" অংশে যা আছে আর যা তুমি নিশ্চিতভাবে জানো তা-ই বলবে। কিছু বানাবে না। যা শুধু দাবি বা লোককথা, সেখানে "বলা হয়", "দাবি করা হয়", "অনেকে বিশ্বাস করেন" ব্যবহার করবে। সাল, জায়গা, সংখ্যা নিয়ে সন্দেহ থাকলে বাদ দেবে।
- গঠন: মোট ১৮ থেকে ২২টি দৃশ্য। প্রতিটি দৃশ্যে ১ থেকে ৩টি ছোট বাক্য (সর্বোচ্চ ২০০ অক্ষর)।
  ১) প্রথম ২-৩টি দৃশ্য = হুক: ঘটনার সবচেয়ে অদ্ভুত, নথিভুক্ত মুহূর্তটা সরাসরি দেখাও (ভূমিকা, সালাম, "আজ আমরা জানব" — এসব একদম নয়)।
  ২) তারপর একটি দৃশ্যে সাল আর জায়গা (এই দৃশ্যে card দেবে)।
  ৩) তারপর ঘটনাগুলো পরপর, উত্তেজনা বাড়িয়ে। সাক্ষী, প্রমাণ, রেকর্ডিং।
  ৪) একটি মোড়/চমক।
  ৫) সন্দেহবাদীদের ব্যাখ্যা বা স্বীকারোক্তি সৎভাবে বলবে।
  ৬) শেষ দৃশ্য: একটি খোলা প্রশ্ন, যাতে দর্শক ভাবতে থাকে।
- নিষেধ: রক্তারক্তি বা বীভৎস বর্ণনা, শিশুদের ওপর নির্যাতনের বিবরণ, কোনো ধর্ম/জাতি/দেশকে অপমান, রাজনীতি, আত্মহত্যার পদ্ধতি, কাউকে অপরাধী বলে রায় দেওয়া — এসব নয়। জীবিত সাধারণ মানুষের পুরো নাম এড়িয়ে চলো ("এক মা", "এগারো বছরের মেয়ে")।
- ছবি: প্রতিটি দৃশ্যের ছবি কোড দিয়ে আঁকা হয় (রাতের ছায়াচিত্র — মানুষ কালো ছায়ামূর্তি)। তুমি শুধু নিচের তালিকা থেকে বেছে দেবে, বর্ণনার সাথে মিলিয়ে:
  set (জায়গা) অবশ্যই এর একটি: sea (খোলা সমুদ্র, দূরে দ্বীপ ও বাতিঘর), coast (পাথুরে উপকূল, ঘাট), house (একটা বাড়ির বাইরে), street (শহরের রাস্তা, সারি সারি বাড়ি), village (গ্রাম, কুঁড়েঘর, তালগাছ), forest (বন), room (ঘরের ভেতর), corridor (লম্বা বারান্দা/হলওয়ে, শেষে দরজা), graveyard (কবরস্থান, গির্জা), mountain (বরফঢাকা পাহাড়), road (নির্জন রাস্তা, গাড়ি), castle (দুর্গ/প্রাসাদ/ধ্বংসাবশেষ), desk (টেবিলের ওপর একটা জিনিসের কাছ থেকে দেখা — প্রমাণ, চিঠি, ছবি, রেকর্ডার), sky (রাতের আকাশ), map (পুরোনো মানচিত্রে জায়গাটা চিহ্নিত — শুধু card-এর দৃশ্যে)
  variant (ঐচ্ছিক): house-এ cottage/mansion/town/hut; forest-এ pine/bare; castle-এ ruin/fort; sea-তে old (পালতোলা জাহাজ)
  prop (দৃশ্যের মূল জিনিস, একটি): none, chair, table, bed, clock, cupboard, mirror, cradle, doll, radio, phone, candle, book, letter, photo, recorder, car, carriage, boat, ship, well, tent, lighthouse, tree, coat
  actors (০ থেকে ৩ জন): man, woman, child, old, officer, figure (figure = রহস্যময় ছায়ামূর্তি)। সমুদ্র, desk, map-এ actors দেবে না।
  action: stand, walk, run, lantern (লণ্ঠন হাতে খোঁজা), sit
  event (যা ঘটবে, একটি): none, lightning (বিদ্যুৎ চমক), door_opens (দরজা নিজে খুলে যায়), light_flicker (আলো কেঁপে নিভে যায়), object_moves (prop নিজে সরে যায়), shadow_appears (ছায়ামূর্তি দেখা দেয়), lights_in_sky (আকাশে অদ্ভুত আলো), vanish (মানুষগুলো মিলিয়ে যায়), fog_rolls (কুয়াশা ঘনিয়ে আসে)
  light: on বা off (ঘরের বাতি/বাতিঘরের আলো জ্বলছে কি না)
  পরপর দুই দৃশ্যে একই set + একই prop দেবে না; গল্প যেখানে যায় ছবিও সেখানে যাবে। পুরো ভিডিওতে অন্তত ৫ রকম set ব্যবহার করবে। shadow_appears সর্বোচ্চ ৩ বার।
- caption = পর্দায় বড় করে দেখানোর জন্য সেই দৃশ্যের মূল কথা, ২ থেকে ৫ শব্দ, বাংলায় (না লাগলে খালি "")। hi = caption-এর যে শব্দটা হলুদ হবে (caption-এর ভেতর থেকে হুবহু)।
- card = শুধু সাল-জায়গার দৃশ্যে: {"big": "সাল বাংলা অঙ্কে, যেমন ১৯৭৭", "small": "শহর, দেশ"}। অন্য দৃশ্যে card দেবে না।
- mood অবশ্যই এর একটি: calm (সাধারণ বর্ণনা), tense (উত্তেজনা বাড়ছে), shock (হঠাৎ চমক — পুরো ভিডিওতে সর্বোচ্চ ৪ বার), reveal (অন্ধকার থেকে কিছু প্রকাশ পাচ্ছে), sad
- motion: in, out, left, right, up, down (ক্যামেরা নড়া; পরপর একই দেবে না)। focus: left, center, right (ছবির মূল জিনিস কোন দিকে)।
- weather: none, rain, fog, snow, dust (ঘরের ভেতর হলে none বা dust)।
- sfx = সেই দৃশ্যের শব্দ, ০ থেকে ২টি, শুধু এই তালিকা থেকে: knock, scrape, thud, impact, door, steps, heartbeat, whisper, clock, wind, thunder, bell, static, paper, water, growl, riser
- শিরোনাম: ৭০ অক্ষরের মধ্যে, কৌতূহল জাগানো, সত্যি (মিথ্যা বা অতিরঞ্জিত নয়)। thumb_text = থাম্বনেইলের ২ থেকে ৪ শব্দ; thumb_hi = তার যে অংশ লাল বাক্সে থাকবে; thumb_scene = যে দৃশ্যের ছবি থাম্বনেইল হবে (০ থেকে গোনা; সবচেয়ে চোখে পড়ার মতো একটি জিনিসওয়ালা দৃশ্য)।
"""
SCHEMA = """
শুধু এই JSON দাও, আর কিছু নয়:
{"title": "", "short_title": "শর্টসের শিরোনাম (৬০ অক্ষরের মধ্যে)", "thumb_text": "", "thumb_hi": "", "thumb_scene": 0,
 "place": "শহর, দেশ", "year": "১৯৭৭",
 "description": "ইউটিউব বিবরণ: ৩-৪ লাইনে ঘটনার সারাংশ (শেষটা না বলে), শেষে ৫টি হ্যাশট্যাগ",
 "tags": ["১০-১২টি ট্যাগ, বাংলা ও ইংরেজি মিলিয়ে"],
 "sources": ["তথ্যসূত্রের নাম (লিংক নয়)"],
 "comment_q": "দর্শকদের জন্য একটি প্রশ্ন",
 "scenes": [{"text": "বর্ণনা", "set": "house", "variant": "", "prop": "none", "actors": [], "action": "stand", "event": "none", "light": "on", "caption": "", "hi": "", "mood": "calm", "motion": "in", "weather": "none", "sfx": []}]}
"""

def write_script(topic, facts, recent_titles):
    prompt = (RULES + f"\nবিষয়: {topic}\n\nতথ্য (যাচাই করা নোট):\n{facts or '(আলাদা নোট নেই — শুধু সুপরিচিত, নিশ্চিত তথ্য ব্যবহার করবে; সন্দেহ থাকলে বাদ দেবে)'}\n\n"
              f"আগের ভিডিওগুলোর শিরোনাম (এগুলোর মতো হবে না): {', '.join(recent_titles[-15:]) or 'নেই'}\n" + SCHEMA)
    body = lambda m: {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}], 'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.8}}
    m, js = G._try_models(G.TEXT_MODELS, body)
    txt = re.sub(r'^```(json)?|```$', '', _text(js).strip(), flags=re.M)
    return json.loads(txt), m

def validate(ep):
    """clean a script (from Gemini or from seed/); raises AssertionError when it cannot be used"""
    assert isinstance(ep, dict) and ep.get('title') and isinstance(ep.get('scenes'), list), 'missing title/scenes'
    scenes = []
    for sc in ep['scenes']:
        if not isinstance(sc, dict): continue
        text = str(sc.get('text', '')).strip()
        if len(text) < 6: continue
        n = len(scenes) + 1; sc['id'] = f's{n:02d}' if not re.fullmatch(r's\d\d', str(sc.get('id', ''))) else sc['id']; sc['text'] = text[:320]
        sc['image'] = str(sc.get('image', '')).strip()[:700]
        if sc.get('set') or not sc['image']:               # code-drawn scene
            if sc.get('set') not in KIT.SETS: sc['set'] = 'house'
            if sc.get('prop') not in KIT.PROPS: sc['prop'] = 'none'
            sc['actors'] = [a for a in (sc.get('actors') or []) if a in KIT.ACTORS][:3]
            if sc.get('action') not in KIT.ACTIONS: sc['action'] = 'stand'
            if sc.get('event') not in KIT.EVENTS: sc['event'] = 'none'
            if sc.get('light') not in ('on', 'off'): sc.pop('light', None)
            sc['variant'] = str(sc.get('variant') or '')[:12]
        sc['caption'] = str(sc.get('caption') or '').strip()[:60]; sc['hi'] = str(sc.get('hi') or '').strip()[:40]
        if sc.get('mood') not in MOODS: sc['mood'] = 'calm'
        if sc.get('motion') not in MOTIONS: sc['motion'] = MOTIONS[n % 6]
        if sc.get('focus') not in FOCUS: sc['focus'] = 'center'
        if sc.get('weather') not in WEATHER: sc['weather'] = 'none'
        sc['sfx'] = [x for x in (sc.get('sfx') or []) if x in SFX][:2]
        c = sc.get('card')
        if not (isinstance(c, dict) and str(c.get('big', '')).strip()): sc.pop('card', None)
        else: sc['card'] = {'big': str(c['big']).strip()[:14], 'small': str(c.get('small', '')).strip()[:40]}
        scenes.append(sc)
    assert len(scenes) >= 8, 'too short'
    ids = [s['id'] for s in scenes]; assert len(set(ids)) == len(ids), 'duplicate scene ids'
    shocks = 0
    for sc in scenes:
        if sc['mood'] == 'shock':
            shocks += 1
            if shocks > 5: sc['mood'] = 'tense'
        if sc.get('img') and sc['img'] not in ids: sc.pop('img')
    ep['scenes'] = scenes; ep['title'] = str(ep['title']).strip()[:95]
    ep.setdefault('short_title', ep['title']); ep.setdefault('description', ep['title']); ep.setdefault('comment_q', 'আপনার কী মনে হয়? কমেন্টে জানান।')
    ep['tags'] = [str(t)[:40] for t in (ep.get('tags') or [])][:14]; ep['sources'] = [re.sub(r'https?://\S+', '', str(s)).strip()[:90] for s in (ep.get('sources') or [])][:6]
    try: ep['thumb_scene'] = max(0, min(len(scenes) - 1, int(ep.get('thumb_scene', 0))))
    except Exception: ep['thumb_scene'] = 0
    return ep

_voice_ok = {}
def tts(lines, variant=0):
    """narrator reads the scenes one after another with long pauses between them. Returns (pcm s16le bytes, sample rate)."""
    text = _ask(lines, variant)
    last = None
    for m in G.TTS_MODELS[:1]:      # only the main narrator model: the fallback models read the style aloud / sound different; when its free quota is out, wait
        m = m.strip()
        if not m or m in G._dead: continue
        for v in ([_voice_ok[m]] if m in _voice_ok else NARRATOR_VOICES):
            body = {'contents': [{'role': 'user', 'parts': [{'text': text}]}],
                    'generationConfig': {'responseModalities': ['AUDIO'], 'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': v}}}}}
            try: js = G._post(m, body, timeout=300)
            except (G.QuotaExhausted, LookupError) as e: last = e; break
            except RuntimeError as e:
                last = e
                if 'voice' in str(e).lower(): continue
                break
            try: part = js['candidates'][0]['content']['parts'][0]['inlineData']
            except (KeyError, IndexError): last = RuntimeError('no audio'); continue
            mm = re.search(r'rate=(\d+)', part.get('mimeType', '')); _voice_ok[m] = v
            return base64.b64decode(part['data']), int(mm.group(1)) if mm else 24000
    raise G.QuotaExhausted(f'TTS unavailable: {last}')
