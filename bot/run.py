"""One pipeline step-run. Safe to call repeatedly (e.g. every few hours): it resumes wherever the last run stopped.
script -> voices (free Gemini quota; stops & resumes next run when exhausted) -> render -> upload YouTube/Facebook -> done."""
import os, sys, json, time, datetime, random, traceback, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gemini, voice, engine, upload

ROOT = os.path.abspath(os.path.join(HERE, '..'))
STATE_DIR = os.path.join(ROOT, 'state')
STATE = os.path.join(STATE_DIR, 'state.json')
CFG = json.load(open(os.path.join(ROOT, 'config.json')))
OUT = os.path.join(ROOT, 'out')

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

def load():
    if os.path.exists(STATE): return json.load(open(STATE))
    return {'current': None, 'episodes': {}, 'used_topics': [], 'last_published': None}

def save(st):
    os.makedirs(STATE_DIR, exist_ok=True)
    json.dump(st, open(STATE, 'w'), ensure_ascii=False, indent=1)

def now():
    return datetime.datetime.now(datetime.timezone.utc)

# ------------------------------------------------------------------ script validation
def validate(ep):
    names = set(engine.NAMES)
    assert ep.get('title') and ep.get('scenes'), 'missing title/scenes'
    n = 0; scenes = []
    for sc in ep['scenes']:
        if sc.get('location') not in engine.LOCATIONS: sc['location'] = random.choice(engine.LOCATIONS)
        lines = []
        for l in sc.get('lines', []):
            if l.get('who') not in names or not str(l.get('text', '')).strip(): continue
            n += 1
            l['id'] = f'l{n:03d}'
            l['text'] = str(l['text']).strip()[:160]
            if l.get('emotion') not in engine.EMOTIONS: l['emotion'] = 'calm'
            if l.get('action') not in engine.ACTIONS[l['who']]: l['action'] = 'none'
            lines.append(l)
        if not lines: continue
        sc['lines'] = lines
        sc['present'] = [c for c in sc.get('present', []) if c in names]
        sc['enter'] = [c for c in sc.get('enter', []) if c in names]
        cast = []
        for c in sc.get('order', []) + sc['present'] + sc['enter'] + [l['who'] for l in lines]:
            if c in names and c not in cast: cast.append(c)
        sc['order'] = cast[:3]
        scenes.append(sc)
    assert len(scenes) >= 1 and n >= 8, 'too short'
    ep['scenes'] = scenes
    ss = ep.get('short_scene', 0)
    if not isinstance(ss, int) or not (0 <= ss < len(scenes)): ss = 0
    ep['short_scene'] = ss
    ep.setdefault('lesson', ''); ep.setdefault('description', ep['title']); ep.setdefault('tags', [])
    return ep

# ------------------------------------------------------------------ stages
def stage_script(st):
    topics = json.load(open(os.path.join(ROOT, 'topics.json')))
    left = [t for t in topics if t not in st['used_topics']]
    if not left:
        st['used_topics'] = []; left = topics
    topic = random.choice(left)
    recent = [e['title'] for e in st['episodes'].values() if e.get('title')]
    news = None
    if len(st['episodes']) % CFG.get('news_every', 3) == 2:  # every 3rd episode: something fresh from the news
        news = gemini.news_topic(recent)
    if news: topic = news
    log('writing script:', topic)
    ep, model = gemini.write_episode(topic, recent)
    ep = validate(ep)
    eid = now().strftime('%Y%m%d-%H%M')
    d = os.path.join(STATE_DIR, 'episodes', eid); os.makedirs(os.path.join(d, 'voice'), exist_ok=True)
    json.dump(ep, open(os.path.join(d, 'script.json'), 'w'), ensure_ascii=False, indent=1)
    st['episodes'][eid] = {'title': ep['title'], 'topic': topic, 'stage': 'voice', 'created': now().isoformat(), 'model': model}
    if not news: st['used_topics'].append(topic)
    st['current'] = eid
    save(st)
    log('script ok:', ep['title'], sum(len(s['lines']) for s in ep['scenes']), 'lines')

def stage_voice(st, eid):
    d = os.path.join(STATE_DIR, 'episodes', eid); vd = os.path.join(d, 'voice')
    ep = json.load(open(os.path.join(d, 'script.json')))
    todo = {}
    for sc in ep['scenes']:
        for l in sc['lines']:
            if not os.path.exists(os.path.join(vd, l['id'] + '.wav')): todo.setdefault(l['who'], []).append(l)
    batch = CFG.get('tts_batch', 6)
    for who, lines in todo.items():
        i = 0
        while i < len(lines):
            chunk = lines[i:i + batch]
            log('tts', who, [l['id'] for l in chunk])
            pcm, rate = gemini.tts(who, chunk)  # may raise QuotaExhausted -> resume next run
            if not voice.split_take(who, pcm, rate, chunk, vd):
                if len(chunk) == 1:
                    raise RuntimeError('could not process single line ' + chunk[0]['id'])
                log('split failed, retrying smaller batches')
                batch = max(1, len(chunk) // 2); continue
            i += len(chunk)
            save(st)
    st['episodes'][eid]['stage'] = 'render'; save(st)

BD = datetime.timezone(datetime.timedelta(hours=6))

def in_window():
    """post only in the Bangladesh evening (config post_hours_bd, default 18-23)"""
    h0, h1 = CFG.get('post_hours_bd', [18, 23])
    return h0 <= datetime.datetime.now(BD).hour < h1 or '--now' in sys.argv

def chunks_for(ep, vd):
    """split scenes into Short-sized clips (<= ~52 s of speech, >= 3 lines)"""
    out = []
    for si, sc in enumerate(ep['scenes']):
        durs = [engine.wav_dur(os.path.join(vd, l['id'] + '.wav')) + 0.55 for l in sc['lines']]
        i = 0
        while i < len(durs):
            j = i; tot = 0.0
            while j < len(durs) and tot + durs[j] <= 52: tot += durs[j]; j += 1
            if j == i: j = i + 1
            if j - i >= 3 or tot >= 20: out.append([si, i, j])
            i = j
    ss_ = ep.get('short_scene', 0)
    out.sort(key=lambda c: (c[0] != ss_, c[0], c[1]))  # the writer's favourite scene first
    return out[:CFG.get('max_shorts_per_episode', 6)]

def desc_for(ep, yt=None):
    ch = CFG.get('channel_name', 'ভোলা মিনি টমি')
    d = ep.get('description', '')
    if yt: d += f"\n\n▶ পুরো পর্ব YouTube-এ: https://youtu.be/{yt}"
    return d + f"\n\n{ch} — নিয়মিত নতুন শিক্ষামূলক মজার কার্টুন।"

def stage_render_upload(st, eid):
    if not (upload.yt_enabled() or upload.fb_enabled()):
        log('no YouTube/Facebook connected yet; episode kept ready, will render and post once connected'); return
    d = os.path.join(STATE_DIR, 'episodes', eid)
    ep = json.load(open(os.path.join(d, 'script.json')))
    meta = st['episodes'][eid]
    os.makedirs(OUT, exist_ok=True)
    wide, thumb = os.path.join(OUT, f'{eid}_episode.mp4'), os.path.join(OUT, f'{eid}_thumb.png')
    vd = os.path.join(d, 'voice')
    if not os.path.exists(wide):
        log('render episode'); engine.render(os.path.join(d, 'script.json'), vd, wide)
    if not os.path.exists(thumb):
        engine.thumbnail(ep, vd, thumb)
    tags = list(dict.fromkeys(ep.get('tags', []) + CFG.get('extra_tags', [])))
    up = meta.setdefault('uploads', {})
    errors = []
    def attempt(key, fn):
        if up.get(key): return
        try:
            up[key] = fn(); log('uploaded', key, up[key]); save(st)
        except Exception as e:
            errors.append(f'{key}: {e}'); log('upload failed', key, e)
    if upload.yt_enabled():
        attempt('youtube', lambda: upload.yt_upload(wide, ep['title'], desc_for(ep), tags, thumb.replace('.png', '.jpg'), CFG.get('privacy', 'public')))
    if upload.fb_enabled():
        attempt('facebook', lambda: upload.fb_video(wide, ep['title'], desc_for(ep, up.get('youtube'))))
        if not up.get('facebook') and up.get('youtube'):  # FB video service refused -> at least post the YouTube link
            attempt('facebook', lambda: upload.fb_link(ep['title'] + '\n\n' + ep.get('description', ''), f"https://youtu.be/{up['youtube']}"))
    meta['tries'] = meta.get('tries', 0) + 1
    # only block (and retry next run) if NOTHING got posted; one platform failing must not hold the other back
    if errors and not any(up.values()) and meta['tries'] < 4:
        save(st); raise RuntimeError('; '.join(errors))
    if errors: log('posted with some errors (will not block):', '; '.join(errors)[:300])
    meta['stage'] = 'done'; meta['done'] = now().isoformat(); meta['errors'] = errors
    titles = ep.get('short_titles') or []
    q = st.setdefault('short_queue', [])
    for k, c in enumerate([] if meta.get('shorts_queued') else chunks_for(ep, vd)):
        q.append({'eid': eid, 'clip': c, 'title': (titles[k] if k < len(titles) else (ep.get('short_title') if k == 0 else f"{ep['title']} — {k + 1}"))})
    meta['shorts_queued'] = True
    st['current'] = None; st['last_published'] = now().isoformat()
    save(st)
    log('episode published', eid, 'shorts queued:', len(q))

def stage_short(st):
    """one Short + Reel per day, from the queue"""
    q = st.get('short_queue') or []
    today = datetime.datetime.now(BD).date().isoformat()
    cnt = st.get('shorts_today') or {}
    if cnt.get('day') != today: cnt = {'day': today, 'n': 0}
    if not q or cnt['n'] >= CFG.get('max_shorts_per_day', 3): return False
    if not (upload.yt_enabled() or upload.fb_enabled()): return False
    item = q[0]; eid = item['eid']
    d = os.path.join(STATE_DIR, 'episodes', eid); vd = os.path.join(d, 'voice')
    ep = json.load(open(os.path.join(d, 'script.json')))
    ep['short_title'] = item['title'] or ep.get('short_title') or ep['title']
    sp = os.path.join(OUT, f'{eid}_short_script.json'); os.makedirs(OUT, exist_ok=True)
    json.dump(ep, open(sp, 'w'), ensure_ascii=False)
    out = os.path.join(OUT, f"{eid}_short_{item['clip'][0]}_{item['clip'][1]}.mp4")
    if not os.path.exists(out):
        log('render short', item['clip']); engine.render(sp, vd, out, fmt='short', only_scene=item['clip'])
    yt_full = st['episodes'].get(eid, {}).get('uploads', {}).get('youtube')
    tags = list(dict.fromkeys(ep.get('tags', []) + CFG.get('extra_tags', [])))
    up = item.setdefault('uploads', {}); errors = []
    title = ep['short_title'][:90] + ' #Shorts'
    if upload.yt_enabled() and not up.get('youtube'):
        try: up['youtube'] = upload.yt_upload(out, title, desc_for(ep, yt_full), tags, None, CFG.get('privacy', 'public')); save(st)
        except Exception as e: errors.append(f'yt short: {e}')
    if upload.fb_enabled() and not up.get('facebook'):
        try: up['facebook'] = upload.fb_reel(out, ep['short_title'] + '\n' + desc_for(ep, yt_full)); save(st)
        except Exception as e: errors.append(f'fb reel: {e}')
    item['tries'] = item.get('tries', 0) + 1
    if errors and item['tries'] < 3:
        save(st); raise RuntimeError('; '.join(errors))
    q.pop(0); st['last_short_day'] = today; cnt['n'] += 1; st['shorts_today'] = cnt
    st.setdefault('shorts_done', []).append({'eid': eid, 'clip': item['clip'], 'uploads': up, 'errors': errors, 'day': today})
    st['shorts_done'] = st['shorts_done'][-60:]
    if not any(x['eid'] == eid for x in q) and st['episodes'].get(eid, {}).get('stage') == 'done':
        shutil.rmtree(vd, ignore_errors=True)  # keep the repo small
    save(st); log('short published', item['clip'])
    return True

def due(st):
    if not st.get('last_published'): return True
    last = datetime.datetime.fromisoformat(st['last_published'])
    return (now() - last).total_seconds() >= CFG.get('hours_between_episodes', 48) * 3600 - 1800

def recover(st):
    if not (upload.yt_enabled() or upload.fb_enabled()) or st.get('current'): return
    for eid, m in sorted(st['episodes'].items()):
        vd = os.path.join(STATE_DIR, 'episodes', eid, 'voice')
        if m.get('stage') == 'done' and not m.get('uploads') and not m.get('errors') and os.path.isdir(vd):
            log('re-posting episode that finished before uploads were connected:', eid)
            m['stage'] = 'render'; m['tries'] = 0; st['current'] = eid
            st['short_queue'] = [x for x in st.get('short_queue', []) if x['eid'] != eid]
            save(st); return
    if not upload.fb_enabled(): return
    for eid, m in sorted(st['episodes'].items()):
        vd = os.path.join(STATE_DIR, 'episodes', eid, 'voice')
        up = m.get('uploads') or {}
        if st.get('short_queue') or due(st): return  # FB re-try only when the bot is otherwise idle
        if m.get('stage') == 'done' and up.get('youtube') and not up.get('facebook') and m.get('fb_retry', 0) < 2 and os.path.isdir(vd):
            log('retrying Facebook for', eid)
            m['fb_retry'] = m.get('fb_retry', 0) + 1; m['shorts_queued'] = True
            m['stage'] = 'render'; m['tries'] = 0; st['current'] = eid
            save(st); return

def main():
    st = load()
    try:
        recover(st)
        window = in_window()
        if not st.get('current') and (due(st) or '--force' in sys.argv):
            stage_script(st)
        eid = st.get('current')
        if eid and st['episodes'][eid]['stage'] == 'voice': stage_voice(st, eid)
        if window:
            if eid and st['episodes'][eid]['stage'] == 'render':
                stage_render_upload(st, eid)
            elif not stage_short(st):
                log('nothing to post right now')
        else:
            log('outside the evening posting window; voices/scripts prepared, posting later')
    except gemini.QuotaExhausted as e:
        log('free Gemini quota used up for now; will continue on a later run.', str(e)[:200])
        save(st)
        try:
            if in_window(): stage_short(st)
        except Exception: traceback.print_exc()
        save(st); return 0
    except Exception:
        traceback.print_exc()
        eid = st.get('current')
        if eid and eid in st['episodes']:
            m = st['episodes'][eid]; m['fails'] = m.get('fails', 0) + 1
            if m['fails'] >= 6:
                log('episode keeps failing, skipping it:', eid); m['stage'] = 'failed'; st['current'] = None
        save(st); return 1
    return 0

if __name__ == '__main__':
    sys.exit(main())
