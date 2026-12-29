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
    prompt = ("Research this real, documented case for a careful 8-minute documentary script: " + topic + "\n"
              "Use Google Search. Write a detailed fact sheet in English, 700-1000 words, as short bullet lines under these headings:\n"
              "PLACE AND PEOPLE: exact place, country, what the place looked like, who lived or worked there, the years and dates\n"
              "TIMELINE: every reported event in order with its date, what exactly was seen or heard, and who witnessed it (police, journalists, investigators, neighbours)\n"
              "STRANGEST MOMENT: the single strangest documented moment (good as an opening hook)\n"
              "INVESTIGATION: who investigated, what they did, physical evidence, recordings, photos, official statements, what could not be confirmed\n"
              "EXPLANATIONS: what sceptics and scientists concluded, any confession or accusation of a hoax, each natural explanation and its weak point\n"
              "AFTERMATH: what happened to the people and the place afterwards, what it is like today, books or films made about it\n"
              "STILL UNEXPLAINED: the questions nobody has answered\n"
              "Mark anything that is only a claim or legend with the word CLAIM. Do not invent anything. If sources disagree, say so.\n"
              "Last line: 'SOURCES:' then 3-5 source names (publication or site names only, no links).")
    body = lambda m: {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}], 'tools': [{'google_search': {}}], 'generationConfig': {'temperature': 0.3}}
    try:
        m, js = G._try_models(G.TEXT_MODELS, body, dead=G._dead_search, patient=False, timeout=300)
        return _text(js).strip()
    except Exception as e:
        print('search research not available:', str(e)[:900]); return ''

WIKI = 'https://{lang}.wikipedia.org/w/api.php'
def wiki(topic, limit=16000):
    """background reading from Wikipedia (free, no key): the three best-matching articles as plain text, the first one longest. '' on any problem."""
    import requests
    m = re.match(r'[\x20-\x7e]+', topic.strip()); q = re.sub(r'[\s(\[,;:\-]+$', '', m.group(0)) if m else ''
    lang = 'en' if len(q) >= 4 else 'bn'
    if lang == 'bn': q = re.split(r'[—(,]', topic)[0].strip()
    if len(q) < 3: return ''
    H = {'User-Agent': 'BhoyerManchitroBot/1.0 (https://github.com/sumonux26/cartoon-bot)'}; out = []
    try:
        r = requests.get(WIKI.format(lang=lang), params={'action': 'query', 'list': 'search', 'srsearch': q, 'srlimit': 3, 'format': 'json'}, headers=H, timeout=30); r.raise_for_status()
        for k, hit in enumerate(r.json()['query']['search'][:3]):
            e = requests.get(WIKI.format(lang=lang), params={'action': 'query', 'prop': 'extracts', 'explaintext': 1, 'exsectionformat': 'plain', 'redirects': 1, 'pageids': hit['pageid'], 'format': 'json'}, headers=H, timeout=30); e.raise_for_status()
            txt = next(iter(e.json()['query']['pages'].values())).get('extract', '')
            txt = re.split(r'\n(?:See also|References|Notes|Citations|Bibliography|Further reading|External links|Sources|তথ্যসূত্র|আরও দেখুন|বহিঃসংযোগ)\s*\n', txt)[0]
            txt = re.sub(r'\n{3,}', '\n\n', txt).strip()[:int(limit * (0.6 if k == 0 else 0.2))]
            if len(txt) > 200: out.append('### Wikipedia article: ' + hit['title'] + '\n' + txt)
    except Exception as e:
        print('wikipedia failed:', str(e)[:200])
    return '\n\n'.join(out)

def background(topic):
    """everything we can find about the case: a searched fact sheet (when Google Search is available to the free key) and Wikipedia"""
    a = research(topic); b = wiki(topic)
    print('background: search notes %d chars, wikipedia %d chars' % (len(a), len(b)))
    if b: b = "WIKIPEDIA (three articles found by title search; some may be about something else - use only what is about this case; say 'Wikipedia' in sources):\n" + b
    return '\n\n'.join(x for x in (a, b) if x)

RULES = """
তুমি "ভয়ের মানচিত্র" নামের একটি বাংলা ইউটিউব চ্যানেলের স্ক্রিপ্ট লেখক। চ্যানেলটি পৃথিবীর নানা দেশের সত্যিকারের, নথিভুক্ত রহস্যময় ও ভৌতিক ঘটনা বাংলাদেশের দর্শকদের জন্য সহজ বাংলায়, গল্পের মতো করে বলে। একজন পুরুষ বর্ণনাকারী পুরো গল্পটা বলে (কোনো সংলাপ-অভিনয় নেই)। প্রতিটি ভিডিও ৮ মিনিটের একটি ছোট তথ্যচিত্র।

নিয়ম:
- ভাষা: বাংলাদেশের প্রমিত, সহজ, মুখের ভাষার কাছাকাছি বাংলা। ছোট ছোট বাক্য। কঠিন শব্দ, ইংরেজি শব্দের বাড়াবাড়ি নয়। বিদেশি নাম ও জায়গা বাংলা হরফে। সংখ্যা ও সাল বাংলা অঙ্কে বা কথায়।
- তথ্য: শুধু নিচের "তথ্য" অংশে যা আছে আর যা তুমি নিশ্চিতভাবে জানো তা-ই বলবে। কিছু বানাবে না। যা শুধু দাবি বা লোককথা, সেখানে "বলা হয়", "দাবি করা হয়", "অনেকে বিশ্বাস করেন" ব্যবহার করবে। সাল, জায়গা, সংখ্যা নিয়ে সন্দেহ থাকলে বাদ দেবে। "তথ্য" অংশের খুঁটিনাটি (তারিখ, কে কী দেখেছিল, তদন্তে কী মিলল) যত বেশি সম্ভব কাজে লাগাবে — এই খুঁটিনাটিই গল্পকে লম্বা আর বিশ্বাসযোগ্য করে।
- দৈর্ঘ্য (খুব জরুরি): ঠিক ৭টি অধ্যায় (chapters), প্রতিটি অধ্যায়ে ঠিক ৯টি দৃশ্য (scenes) — মোট ৬৩টি দৃশ্য। এর কম হলে স্ক্রিপ্ট বাতিল হবে। প্রতিটি দৃশ্যের text = ২টি পূর্ণ বাক্য (কখনো ৩টি), মোট ১১০ থেকে ১৫০ অক্ষর। এক দৃশ্যে একটাই মুহূর্ত বা একটাই তথ্য, যেটা একটা ছবিতে দেখানো যায়।
- ৭টি অধ্যায় এই ক্রমে (প্রতিটির name = ২-৩ শব্দের বাংলা নাম, ঘটনার সাথে মিলিয়ে তুমি দেবে):
  ১) হুক: ঘটনার সবচেয়ে অদ্ভুত, নথিভুক্ত মুহূর্তটা সরাসরি, ধীরে ধীরে খুলে দেখাও (ভূমিকা, সালাম, "আজ আমরা জানব" — এসব একদম নয়)। শেষ দৃশ্যে প্রশ্ন তোলো: এটা কীভাবে সম্ভব?
  ২) জায়গা ও মানুষ: প্রথম দৃশ্যে সাল আর জায়গা (শুধু এই দৃশ্যে card দেবে)। জায়গাটা কেমন, কারা সেখানে থাকত বা কাজ করত, তাদের রোজকার জীবন, আগে থেকে জায়গাটা নিয়ে কী শোনা যেত।
  ৩) শুরু: প্রথম অদ্ভুত ঘটনাগুলো, একটা একটা করে, তারিখ আর সাক্ষীসহ। প্রথমে সবাই কী ভেবেছিল।
  ৪) চরম মুহূর্ত: ঘটনা বাড়তে থাকে, সাক্ষী বাড়ে, সবচেয়ে ভয়ের রাত বা সবচেয়ে বড় ঘটনাটা বিস্তারিত।
  ৫) তদন্ত: কারা তদন্তে এল (পুলিশ, সাংবাদিক, গবেষক), তারা কী করল, কী প্রমাণ বা রেকর্ডিং মিলল, কী মিলল না।
  ৬) ব্যাখ্যা: সন্দেহবাদী ও বিজ্ঞানীদের ব্যাখ্যা, স্বীকারোক্তি বা প্রতারণার অভিযোগ থাকলে সৎভাবে। প্রতিটি ব্যাখ্যার জোর কোথায়, দুর্বলতা কোথায়।
  ৭) আজ: পরে মানুষগুলোর আর জায়গাটার কী হলো, এখন সেখানে কী আছে, কোন প্রশ্নের উত্তর আজও মেলেনি। একদম শেষ দৃশ্য = একটি খোলা প্রশ্ন, যাতে দর্শক ভাবতে থাকে।
- দর্শক ধরে রাখা: প্রতিটি অধ্যায়ের শেষ দৃশ্যে পরের অংশের জন্য কৌতূহল জাগাও (প্রতিবার ভিন্ন কথায়, যেমন "কিন্তু আসল চমক তখনও বাকি")। একই তথ্য দুবার বলবে না। ফাঁপা কথা ("ঘটনাটা সত্যিই অদ্ভুত") দিয়ে জায়গা ভরাবে না — প্রতিটি দৃশ্যে নতুন তথ্য, নতুন মুহূর্ত।
- নিষেধ: রক্তারক্তি বা বীভৎস বর্ণনা, শিশুদের ওপর নির্যাতনের বিবরণ, কোনো ধর্ম/জাতি/দেশকে অপমান, রাজনীতি, আত্মহত্যার পদ্ধতি, কাউকে অপরাধী বলে রায় দেওয়া — এসব নয়। জীবিত সাধারণ মানুষের পুরো নাম এড়িয়ে চলো ("এক মা", "এগারো বছরের মেয়ে")।
- ছবি: প্রতিটি দৃশ্যের ছবি কোড দিয়ে আঁকা হয় (রাতের ছায়াচিত্র — মানুষ কালো ছায়ামূর্তি)। তুমি শুধু নিচের তালিকা থেকে বেছে দেবে, সেই দৃশ্যের বর্ণনার সাথে হুবহু মিলিয়ে (text-এ যা বলা হচ্ছে ছবিতে ঠিক তা-ই থাকবে):
  set (জায়গা) অবশ্যই এর একটি:
    বাইরে: sea (খোলা সমুদ্র, দূরে দ্বীপ ও বাতিঘর), coast (পাথুরে উপকূল, ঘাট), deck (জাহাজের ডেক, মাস্তুল, হাল), river (নদী, সেতু, নলখাগড়া), house (একটা বাড়ির বাইরে), street (শহরের রাস্তা, সারি সারি বাড়ি), village (গ্রাম, কুঁড়েঘর, তালগাছ), field (খোলা মাঠ, কাকতাড়ুয়া, দূরে খামারবাড়ি), forest (বন), graveyard (কবরস্থান, গির্জা), mountain (বরফঢাকা পাহাড়), cave (গুহার মুখ/খনির সুড়ঙ্গ), road (নির্জন রাস্তা, গাড়ি), rail (রেললাইন, ছোট স্টেশন), castle (দুর্গ/প্রাসাদ/ধ্বংসাবশেষ), sky (রাতের আকাশ)
    ভেতরে: room (শোবার/বসার ঘর), corridor (লম্বা বারান্দা/হলওয়ে, শেষে দরজা), stairs (বাড়ির ভেতরের সিঁড়ি), window (ঘরের ভেতর থেকে বড় জানালা দিয়ে বাইরে দেখা), hall (বড় হলঘর, উঁচু থাম, লম্বা জানালা — গির্জা/প্রাসাদ/পুরোনো ভবনের ভেতর), office (তদন্তকারীর অফিস: টেবিল, দেয়ালে ছবি-সুতো লাগানো প্রমাণের বোর্ড, ফাইলের আলমারি)
    কাছ থেকে: desk (টেবিলের ওপর একটা জিনিস কাছ থেকে দেখা — প্রমাণ, চিঠি, ছবি, খবরের কাগজ, রেকর্ডার), map (পুরোনো মানচিত্রে জায়গাটা চিহ্নিত — শুধু card-এর দৃশ্যে)
  variant (ঐচ্ছিক): house-এ cottage/mansion/town/hut; forest-এ pine/bare; castle-এ ruin/fort; sea ও deck-এ old (পালতোলা জাহাজ); cave-এ mine
  time (বাইরের দৃশ্যে দিনের সময়): night (রাত), dusk (সন্ধ্যা, লালচে আকাশ), dawn (ভোর, ফ্যাকাশে আলো), overcast (মেঘলা দিন — তদন্ত, বর্তমান সময়ের দৃশ্যে)। ভয়ের ঘটনাগুলো night; "জায়গা ও মানুষ" অধ্যায়ে dusk; "তদন্ত", "ব্যাখ্যা", "আজ" অধ্যায়ে overcast বা dawn বেশি।
  prop (দৃশ্যের মূল জিনিস, একটি): none, chair, table, bed, clock, cupboard, mirror, cradle, doll, radio, phone, candle, book, letter, photo, newspaper, recorder, camera, car, carriage, boat, ship, well, tent, lighthouse, tree, coat
  ছোট জিনিস (doll, radio, phone, candle, book, letter, photo, newspaper, recorder) শুধু ভেতরের দৃশ্যে (room, corridor, stairs, window, hall, office) বা desk-এ দেবে; বাইরের দৃশ্যে নয়।
  actors (০ থেকে ৩ জন): man, woman, child, old, officer, figure (figure = রহস্যময় ছায়ামূর্তি)। sea, desk, map-এ actors দেবে না।
  action: stand, walk, run, lantern (লণ্ঠন হাতে খোঁজা), sit
  event (যা ঘটবে, একটি): none, lightning (বিদ্যুৎ চমক), door_opens (দরজা নিজে খুলে যায়), light_flicker (আলো কেঁপে নিভে যায়), object_moves (prop নিজে সরে যায়), shadow_appears (ছায়ামূর্তি দেখা দেয়), lights_in_sky (আকাশে অদ্ভুত আলো), vanish (মানুষগুলো মিলিয়ে যায়), fog_rolls (কুয়াশা ঘনিয়ে আসে)
  light: on বা off (ঘরের বাতি/বাতিঘরের আলো জ্বলছে কি না)
  বৈচিত্র্য: পরপর দুই দৃশ্যে একই set দেবে না — একই বাড়িতে ঘটনা চললেও room → window → stairs → corridor → house এভাবে ঘুরিয়ে দেখাও। পুরো ভিডিওতে অন্তত ১০ রকম set। কোনো set ৮ বারের বেশি নয়। shadow_appears সর্বোচ্চ ৫ বার, তার দুটির মাঝে অন্তত ৬টি দৃশ্য।
- caption = পর্দায় বড় করে দেখানোর জন্য সেই দৃশ্যের মূল কথা, ২ থেকে ৫ শব্দ, বাংলায়। প্রতি ২-৩টি দৃশ্যে একটি দেবে, বাকিগুলোতে খালি ""। hi = caption-এর যে শব্দটা হলুদ হবে (caption-এর ভেতর থেকে হুবহু)।
- card = শুধু ২য় অধ্যায়ের প্রথম দৃশ্যে: {"big": "সাল বাংলা অঙ্কে, যেমন ১৯৭৭", "small": "শহর, দেশ"}, আর সেই দৃশ্যের set = map। অন্য কোনো দৃশ্যে card দেবে না।
- mood অবশ্যই এর একটি: calm (সাধারণ বর্ণনা), tense (উত্তেজনা বাড়ছে), shock (হঠাৎ চমক — পুরো ভিডিওতে সর্বোচ্চ ৬ বার), reveal (অন্ধকার থেকে কিছু প্রকাশ পাচ্ছে), sad। বেশির ভাগ দৃশ্য calm বা tense।
- motion: in, out, left, right, up, down (ক্যামেরা নড়া; পরপর একই দেবে না)।
- weather: none, rain, fog, snow, dust (ঘরের ভেতর হলে none বা dust)।
- sfx = সেই দৃশ্যের শব্দ, ০ থেকে ২টি, শুধু এই তালিকা থেকে: knock, scrape, thud, impact, door, steps, heartbeat, whisper, clock, wind, thunder, bell, static, paper, water, growl, riser
- শিরোনাম: ৭০ অক্ষরের মধ্যে, কৌতূহল জাগানো, সত্যি (মিথ্যা বা অতিরঞ্জিত নয়)। thumb_text = থাম্বনেইলের ২ থেকে ৪ শব্দ; thumb_hi = তার যে অংশ লাল বাক্সে থাকবে। যে দৃশ্যের ছবি থাম্বনেইল হবে (সবচেয়ে চোখে পড়ার মতো একটি জিনিসওয়ালা দৃশ্য), শুধু সেই একটি দৃশ্যে "thumb": true দেবে।
"""
SCHEMA = """
শুধু এই JSON দাও, আর কিছু নয়:
{"title": "", "short_title": "শর্টসের শিরোনাম (৬০ অক্ষরের মধ্যে)", "thumb_text": "", "thumb_hi": "",
 "place": "শহর, দেশ", "year": "১৯৭৭",
 "description": "ইউটিউব বিবরণ: ৩-৪ লাইনে ঘটনার সারাংশ (শেষটা না বলে), শেষে ৫টি হ্যাশট্যাগ",
 "tags": ["১০-১২টি ট্যাগ, বাংলা ও ইংরেজি মিলিয়ে"],
 "sources": ["তথ্যসূত্রের নাম (লিংক নয়)"],
 "comment_q": "দর্শকদের জন্য একটি প্রশ্ন",
 "chapters": [{"name": "অধ্যায়ের নাম",
   "scenes": [{"text": "বর্ণনা (২টি বাক্য)", "set": "house", "variant": "", "time": "night", "prop": "none", "actors": [], "action": "stand", "event": "none", "light": "on", "caption": "", "hi": "", "mood": "calm", "motion": "in", "weather": "none", "sfx": []}]}]}
"""
MIN_LETTERS = 5000        # letters (without spaces) in the whole narration; fewer than this gives a video under about 7 minutes

def letters(ep):
    sc = ep.get('scenes') or [s for c in (ep.get('chapters') or []) if isinstance(c, dict) for s in (c.get('scenes') or [])]
    return sum(len(str(s.get('text', '')).replace(' ', '')) for s in sc if isinstance(s, dict))

def _json(js):
    return json.loads(re.sub(r'^```(json)?|```$', '', _text(js).strip(), flags=re.M))

def write_script(topic, facts, recent_titles, min_letters=MIN_LETTERS):
    """the full 7-chapter script. Asked up to three times; a script that is still too short is sent back once to be lengthened."""
    base = (RULES + f"\nবিষয়: {topic}\n\nতথ্য (যাচাই করা নোট):\n{facts or '(আলাদা নোট নেই — শুধু সুপরিচিত, নিশ্চিত তথ্য ব্যবহার করবে; সন্দেহ থাকলে বাদ দেবে)'}\n\n"
            f"আগের ভিডিওগুলোর শিরোনাম (এগুলোর মতো হবে না): {', '.join(recent_titles[-15:]) or 'নেই'}\n" + SCHEMA)
    best = None; note = ''
    for attempt in range(3):
        body = lambda m: {'contents': [{'role': 'user', 'parts': [{'text': base + note}]}], 'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.8}}
        try: m, js = G._try_models(G.TEXT_MODELS, body, timeout=420); ep = _json(js); n = letters(ep)
        except (ValueError, KeyError, IndexError) as e: print('script attempt', attempt + 1, 'unreadable:', str(e)[:120]); continue
        except G.QuotaExhausted:
            if best is None: raise
            break
        print('script attempt', attempt + 1, m, n, 'letters')
        if best is None or n > best[2]: best = (ep, m, n)
        if n >= min_letters: break
        note = f"\nসতর্কতা: আগের চেষ্টায় স্ক্রিপ্ট ছোট হয়েছিল (মাত্র {n} অক্ষর)। এবার অবশ্যই ৭টি অধ্যায়ে ৯টি করে মোট ৬৩টি দৃশ্য, প্রতিটি দৃশ্যে ২টি পূর্ণ বাক্য (১১০-১৫০ অক্ষর)।\n"
    if best is None: raise RuntimeError('the script could not be read as JSON')
    ep, m, n = best
    if n < min_letters and isinstance(ep.get('chapters'), list):
        try:
            ask = (RULES + f"\nবিষয়: {topic}\n\nতথ্য:\n{facts}\n\nনিচের স্ক্রিপ্টটি ভালো, কিন্তু ছোট ({n} অক্ষর; দরকার অন্তত {min_letters + 600})। একই JSON কাঠামোয় পুরো স্ক্রিপ্টটা আবার দাও: আগের দৃশ্যগুলো রেখে প্রতিটি অধ্যায়ে নতুন দৃশ্য যোগ করো (তথ্য থেকে নতুন খুঁটিনাটি নিয়ে), যাতে প্রতিটি অধ্যায়ে ৯-১০টি দৃশ্য হয় আর প্রতিটি দৃশ্যে ২টি পূর্ণ বাক্য থাকে। কিছু বানাবে না।\n\n"
                   + json.dumps(ep, ensure_ascii=False) + "\n" + SCHEMA)
            body = lambda mm: {'contents': [{'role': 'user', 'parts': [{'text': ask}]}], 'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.7}}
            m2, js = G._try_models(G.TEXT_MODELS, body, timeout=420); ep2 = _json(js); n2 = letters(ep2); print('lengthened script', m2, n2, 'letters')
            if n2 > n: ep, m, n = ep2, m2, n2
        except (ValueError, KeyError, IndexError, G.QuotaExhausted) as e: print('lengthening failed:', str(e)[:120])
    return ep, m

def validate(ep, min_letters=0):
    """clean a script (from Gemini or from seed/); raises AssertionError when it cannot be used"""
    assert isinstance(ep, dict) and ep.get('title'), 'missing title'
    if isinstance(ep.get('chapters'), list) and not ep.get('scenes'):          # chapters -> one flat list; the first scene of a chapter carries its name
        flat = []; no = 0
        for ch in ep['chapters']:
            scs = [s for s in (ch.get('scenes') or []) if isinstance(s, dict) and len(str(s.get('text', '')).strip()) >= 6] if isinstance(ch, dict) else []
            if not scs: continue
            no += 1; scs[0]['chapter'] = str(ch.get('name') or '').strip()[:28]; scs[0]['chap_no'] = no; flat += scs
        ep['scenes'] = flat; ep.pop('chapters')
    assert isinstance(ep.get('scenes'), list), 'missing scenes'
    scenes = []; cards = 0
    for sc in ep['scenes']:
        if not isinstance(sc, dict): continue
        text = str(sc.get('text', '')).strip()
        if len(text) < 6: continue
        n = len(scenes) + 1; sc['id'] = f's{n:02d}' if not re.fullmatch(r's\d\d', str(sc.get('id', ''))) else sc['id']; sc['text'] = text[:320]
        sc['image'] = str(sc.get('image', '')).strip()[:700]
        if sc.get('set') or not sc['image']:               # code-drawn scene
            if sc.get('set') not in KIT.SETS: sc['set'] = 'house'
            if sc.get('prop') not in KIT.PROPS: sc['prop'] = 'none'
            if sc['prop'] in KIT.SMALL and sc['set'] not in ('room', 'corridor', 'desk', 'office', 'hall', 'stairs', 'window'): sc['prop'] = 'none'      # small things are only shown indoors
            sc['actors'] = [a for a in (sc.get('actors') or []) if a in KIT.ACTORS][:3]
            if sc.get('action') not in KIT.ACTIONS: sc['action'] = 'stand'
            if sc.get('event') not in KIT.EVENTS: sc['event'] = 'none'
            if sc.get('light') not in ('on', 'off'): sc.pop('light', None)
            if sc.get('time') not in KIT.TIMES: sc.pop('time', None)
            sc['variant'] = str(sc.get('variant') or '')[:12]
        sc['caption'] = str(sc.get('caption') or '').strip()[:60]; sc['hi'] = str(sc.get('hi') or '').strip()[:40]
        if sc.get('mood') not in MOODS: sc['mood'] = 'calm'
        if sc.get('motion') not in MOTIONS: sc['motion'] = MOTIONS[n % 6]
        if sc.get('focus') not in FOCUS: sc['focus'] = 'center'
        if sc.get('weather') not in WEATHER: sc['weather'] = 'none'
        sc['sfx'] = [x for x in (sc.get('sfx') or []) if x in SFX][:2]
        c = sc.get('card'); cards += 1 if isinstance(c, dict) else 0
        if not (isinstance(c, dict) and str(c.get('big', '')).strip()) or cards > 1: sc.pop('card', None)
        else: sc['card'] = {'big': str(c['big']).strip()[:14], 'small': str(c.get('small', '')).strip()[:40]}
        if sc.get('chapter') is not None: sc['chapter'] = str(sc['chapter'])[:28]; sc['chap_no'] = int(sc.get('chap_no') or 0)
        if sc.pop('thumb', None) is True: ep['thumb_scene'] = len(scenes)
        scenes.append(sc)
    assert len(scenes) >= 8, 'too short'
    assert not min_letters or letters({'scenes': scenes}) >= min_letters, 'script too short: %d letters' % letters({'scenes': scenes})
    ids = [s['id'] for s in scenes]
    if len(set(ids)) != len(ids) or len(scenes) > 99:
        for k, s in enumerate(scenes): s['id'] = 's%03d' % (k + 1) if len(scenes) > 99 else 's%02d' % (k + 1)
    ids = [s['id'] for s in scenes]; shocks = shadows = 0
    for sc in scenes:
        if sc['mood'] == 'shock':
            shocks += 1
            if shocks > max(5, len(scenes) // 9): sc['mood'] = 'tense'
        if sc.get('event') == 'shadow_appears':
            shadows += 1
            if shadows > max(3, len(scenes) // 10): sc['event'] = 'none'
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
