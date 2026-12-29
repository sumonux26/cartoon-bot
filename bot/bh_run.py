"""ভয়ের মানচিত্র — one pipeline step-run; safe to call every hour, it resumes where the last run stopped.
script (seed/ first, then Gemini) -> narrator voice -> scene pictures -> render -> YouTube/Facebook -> later a Short.
  --force : start a new episode now        --dry : render and store test files on the 'media' release, post nothing"""
import os, sys, json, time, datetime, random, shutil, traceback, subprocess, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gemini, voice, upload, bh_gemini, bh_images, bh_engine

ROOT = os.path.abspath(os.path.join(HERE, '..'))
SD = os.path.join(ROOT, 'state', 'bhoot'); STATE = os.path.join(ROOT, 'state', 'bhoot.json'); OUT = os.path.join(ROOT, 'out'); SEED = os.path.join(ROOT, 'seed')
CFG = json.load(open(os.path.join(ROOT, 'config.json'))).get('bhoot', {})
BD = datetime.timezone(datetime.timedelta(hours=6))
FORCE, DRY = '--force' in sys.argv, '--dry' in sys.argv
voice.FX['narrator'] = 'highpass=f=60'
bh_engine.CHANNEL = CFG.get('channel_name', bh_engine.CHANNEL)
bh_engine.VOICE_PITCH = float(CFG.get('voice_pitch', bh_engine.VOICE_PITCH))

def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def now(): return datetime.datetime.now(datetime.timezone.utc)
def next_reset():
    """when the free daily allowance starts again: midnight Pacific time (+10 minutes)"""
    try:
        from zoneinfo import ZoneInfo
        p = datetime.datetime.now(ZoneInfo('America/Los_Angeles')); nxt = (p + datetime.timedelta(days=1)).replace(hour=0, minute=10, second=0, microsecond=0)
        return nxt.astimezone(datetime.timezone.utc)
    except Exception: return now() + datetime.timedelta(hours=2)
def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {'current': None, 'episodes': {}, 'used_topics': [], 'used_seeds': [], 'last_published': None, 'shorts': []}
def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True); json.dump(st, open(STATE, 'w'), ensure_ascii=False, indent=1)
def edir(eid): return os.path.join(SD, eid)
def script(eid): return json.load(open(os.path.join(edir(eid), 'script.json')))

def due(st):
    if not CFG.get('auto', True): return False            # scheduled posting is switched off in config.json; only manual runs work
    h0, h1 = CFG.get('episode_hours_bd', [18, 23]); bd = datetime.datetime.now(BD)
    if not (h0 <= bd.hour < h1): return False
    today = sum(1 for m in st['episodes'].values() if not m.get('forced') and datetime.datetime.fromisoformat(m['created']).astimezone(BD).date() == bd.date())
    if today >= CFG.get('episodes_per_day', 1): return False
    lp = st.get('last_published')
    return not lp or (now() - datetime.datetime.fromisoformat(lp)).total_seconds() >= CFG.get('min_hours_between', 6) * 3600

# ------------------------------------------------------------------ stages
def stage_script(st):
    eid = now().strftime('%Y%m%d-%H%M'); d = edir(eid)
    seeds = sorted(s for s in (os.listdir(SEED) if os.path.isdir(SEED) else []) if os.path.exists(os.path.join(SEED, s, 'script.json')) and s not in st['used_seeds'])
    if seeds:                                   # ready-made episodes (script + pictures) come first
        s = seeds[0]; ep = bh_gemini.validate(json.load(open(os.path.join(SEED, s, 'script.json'))))
        os.makedirs(os.path.join(d, 'voice'), exist_ok=True); os.makedirs(os.path.join(d, 'img'), exist_ok=True)
        if os.path.isdir(os.path.join(SEED, s, 'img')): shutil.copytree(os.path.join(SEED, s, 'img'), os.path.join(d, 'img'), dirs_exist_ok=True)
        if os.path.isdir(os.path.join(SEED, s, 'voice')): shutil.copytree(os.path.join(SEED, s, 'voice'), os.path.join(d, 'voice'), dirs_exist_ok=True)
        st['used_seeds'].append(s); topic, model = 'seed:' + s, 'seed'
    else:
        topics = json.load(open(os.path.join(ROOT, 'bh_topics.json'))); left = [t for t in topics if t not in st['used_topics']]
        if not left: log('all topics used; add more to bh_topics.json'); st['used_topics'] = []; left = topics
        nt = os.path.join(ROOT, 'next_topics.json')    # topics Sumon asks for come first
        wish = [t for t in (json.load(open(nt)) if os.path.exists(nt) else []) if isinstance(t, str) and t.strip() and t not in st['used_topics']]
        topic = wish[0] if wish else random.choice(left)
        log('research:', topic); facts = bh_gemini.background(topic)
        log('writing script (facts: %d chars)' % len(facts))
        ep, model = bh_gemini.write_script(topic, facts, [m['title'] for m in st['episodes'].values()], int(CFG.get('min_letters', 5000)))
        ep = bh_gemini.validate(ep, int(CFG.get('min_letters_hard', 3600))); ep['facts'] = facts[:20000]
        os.makedirs(os.path.join(d, 'voice'), exist_ok=True); os.makedirs(os.path.join(d, 'img'), exist_ok=True); st['used_topics'].append(topic)
    json.dump(ep, open(os.path.join(d, 'script.json'), 'w'), ensure_ascii=False, indent=1)
    st['episodes'][eid] = {'title': ep['title'], 'topic': topic, 'stage': 'voice', 'created': now().isoformat(), 'model': model, 'forced': FORCE or DRY,
                           'hold': DRY or (model != 'seed' and not FORCE and CFG.get('hold_auto', False))}   # hold = make test files, wait for approval (a force run)
    st['current'] = eid; save(st); log('script ok:', ep['title'], len(ep['scenes']), 'scenes,', bh_gemini.letters(ep), 'letters'); return eid

def speech_rate(x, lines):
    """Bangla letters per second of actual speech; the narrator normally does 8-14"""
    sec = sum(b - a for a, b in voice.segments(x)) or 1e-6
    return sum(len(l['text'].replace(' ', '')) for l in lines) / sec

VOICE_REV = 4
CALL_GAP = 16                                                            # seconds between narrator calls (the free narrator allows about 3 calls a minute and 15 a day)
def _take(lines, attempt, last):
    """one narrator take of these lines -> (samples at 48 kHz, letters per second) or (None, rate) when the speed is wrong.
    A style text is read aloud by the narrator, so we only send the words: '## Transcript:' first, then the bare text."""
    pcm, rate = bh_gemini.tts(lines, 1 + min(attempt, 1))                 # may raise QuotaExhausted -> resume on a later run
    x = voice.pcm_to_float(pcm, rate); r = speech_rate(x, lines); ok = 7.0 <= r <= 17.0 or (last and 5.5 <= r <= 20)
    log('narrator', lines[0]['id'] + ('-' + lines[-1]['id'] if len(lines) > 1 else ''), '%.1f s, %.1f letters/s' % (len(x) / voice.SR, r), 'ok' if ok else 'rejected'); time.sleep(CALL_GAP)
    return (x if ok else None), r
def _clip_ok(path, sc):
    """a saved scene clip must hold about the right amount of speech for its text"""
    try:
        import wave, numpy as np
        w = wave.open(path); x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768; w.close()
        return 6.0 <= speech_rate(x, [sc]) <= 19.0
    except Exception: return False
def _ff(*a): subprocess.run(['ffmpeg', '-y', '-v', 'error'] + list(a), check=True)
def _clip(vd, sid):
    for e in ('.ogg', '.wav'):
        if os.path.exists(os.path.join(vd, sid + e)): return os.path.join(vd, sid + e)
    return None
def voice_ready(eid, ep):
    """folder with one .wav per scene for the renderer; the clips are kept in the repo as small .ogg files"""
    vd = os.path.join(edir(eid), 'voice'); wd = os.path.join(OUT, eid + '_voice'); os.makedirs(wd, exist_ok=True)
    for sc in ep['scenes']:
        dst = os.path.join(wd, sc['id'] + '.wav'); src = _clip(vd, sc['id'])
        if os.path.exists(dst): continue
        if not src: raise RuntimeError('missing voice for scene ' + sc['id'])
        if src.endswith('.wav'): shutil.copy(src, dst)
        else: _ff('-i', src, '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le', dst + '.tmp.wav'); os.replace(dst + '.tmp.wav', dst)
    return wd
def blocks(todo, order, max_letters, max_scenes):
    """neighbouring scenes are read in one narrator call: a 7-8 minute episode then needs about ten calls"""
    out = []
    for sc in todo:
        n = len(sc['text'].replace(' ', ''))
        if out and order[sc['id']] == order[out[-1][-1]['id']] + 1 and len(out[-1]) < max_scenes and sum(len(s['text'].replace(' ', '')) for s in out[-1]) + n <= max_letters: out[-1].append(sc)
        else: out.append([sc])
    return out

def stage_voice(st, eid):
    ep = script(eid); vd = os.path.join(edir(eid), 'voice'); os.makedirs(vd, exist_ok=True); meta = st['episodes'][eid]
    if meta.get('voice_rev') != VOICE_REV:                               # takes made by an older, faulty way of asking are read again
        for f in os.listdir(vd):
            if f.endswith(('.wav', '.ogg')) and not os.path.isdir(os.path.join(SEED, meta.get('topic', '')[5:], 'voice')): os.remove(os.path.join(vd, f))
        meta['voice_rev'] = VOICE_REV; save(st)
    for sc in ep['scenes']:                                              # "revoice": true in script.json = the text was corrected by hand, read it again
        if sc.get('revoice'):
            for e in ('.ogg', '.wav'):
                if os.path.exists(os.path.join(vd, sc['id'] + e)): os.remove(os.path.join(vd, sc['id'] + e))
    todo = [sc for sc in ep['scenes'] if not _clip(vd, sc['id'])]
    if todo and 'voice_pitch' not in meta:                               # the narrator's own voice is light and quick; made deeper and a little slower at render
        meta['voice_pitch'] = float(CFG.get('api_voice_pitch', 0.88)); meta['voice_tempo'] = float(CFG.get('api_voice_tempo', 0.94)); save(st)
    tmp = os.path.join(OUT, eid + '_takes'); os.makedirs(tmp, exist_ok=True); order = {sc['id']: k for k, sc in enumerate(ep['scenes'])}
    bl = blocks(todo, order, int(CFG.get('tts_letters', 640)), int(CFG.get('tts_scenes', 8)))
    if bl: log('voice: %d scenes to read in %d narrator calls' % (len(todo), len(bl)))
    for blk in bl:
        best = None; texts = [sc['text'] for sc in blk]
        for attempt in range(2):
            x, r = _take(blk, attempt, attempt == 1)
            if x is None: continue
            cuts, q = voice.split_points(x, texts) if len(blk) > 1 else ([(0.0, len(x) / voice.SR)], 'good')
            voice.save_parts('narrator', x, cuts, blk, tmp)
            bad = [sc['id'] for sc in blk if not _clip_ok(os.path.join(tmp, sc['id'] + '.wav'), sc)]
            rank = ({'good': 0, 'loose': 1, 'rough': 2}[q], len(bad))
            log('  split:', q, 'pauses at', ' '.join('%.1f' % b for a, b in cuts[:-1]), ('| odd clips: ' + ','.join(bad)) if bad else '')
            if best is None or rank < best[0]:
                best = (rank, q, bad)
                for sc in blk: os.replace(os.path.join(tmp, sc['id'] + '.wav'), os.path.join(tmp, 'best_' + sc['id'] + '.wav'))
            if rank == (0, 0): break
        if best is None: raise RuntimeError('narrator keeps returning unusable takes for ' + blk[0]['id'] + '-' + blk[-1]['id'])
        if best[0] != (0, 0): log('  kept the best take anyway (%s, %d odd clips): the words are all there, a picture may change a sentence early or late' % (best[1], len(best[2])))
        for sc in blk:                                                    # small files in the repo: 48 kbit/s Opus instead of wav
            _ff('-i', os.path.join(tmp, 'best_' + sc['id'] + '.wav'), '-c:a', 'libopus', '-b:a', '48k', '-ac', '1', os.path.join(tmp, sc['id'] + '.ogg'))
            os.replace(os.path.join(tmp, sc['id'] + '.ogg'), os.path.join(vd, sc['id'] + '.ogg'))
        if any(sc.pop('revoice', None) for sc in blk): json.dump(ep, open(os.path.join(edir(eid), 'script.json'), 'w'), ensure_ascii=False, indent=1)
        save(st)
    meta['stage'] = 'images'; save(st)

def stage_images(st, eid):
    ep = script(eid); idir = os.path.join(edir(eid), 'img'); os.makedirs(idir, exist_ok=True)
    for k, sc in enumerate(ep['scenes']):
        if sc.get('img') or sc.get('set'): continue          # code-drawn scenes need no picture file
        try: bh_engine.img_path(idir, sc['id']); continue
        except RuntimeError: pass
        m = bh_images.make(sc.get('image') or ep['title'], os.path.join(idir, sc['id'] + '.jpg'), seed=1000 + k)   # may raise ImagesUnavailable
        log('picture', sc['id'], m)
    st['episodes'][eid]['stage'] = 'render'; save(st)

def description(ep, yt=None, marks=None):
    ch = CFG.get('channel_name', 'ভয়ের মানচিত্র'); d = ep.get('description', '')
    if yt: d += f"\n\n▶ পুরো ঘটনা: https://youtu.be/{yt}"
    if marks and len(marks) >= 3:                                         # chapter list (YouTube turns it into chapters)
        d += '\n\nঅধ্যায়:\n' + '\n'.join('%d:%02d %s' % (int(t) // 60, int(t) % 60, re.sub(r'[<>]', '', n)) for t, n in marks)
    if ep.get('sources'): d += '\n\nতথ্যসূত্র: ' + '; '.join(ep['sources'])
    return d + f"\n\n{ch} — পৃথিবীর সত্যিকারের রহস্য আর ভৌতিক ঘটনা, বাংলায়।\nছবিগুলো শিল্পীর কল্পনায় আঁকা চিত্রায়ণ (এআই দিয়ে তৈরি), আসল ছবি নয়। এই ভিডিও ছোট শিশুদের জন্য নয়।"

def tags(ep): return list(dict.fromkeys((ep.get('tags') or []) + CFG.get('extra_tags', [])))

def stage_publish(st, eid, DRY=DRY):
    ep = script(eid); meta = st['episodes'][eid]; d = edir(eid); vd, idir = os.path.join(d, 'voice'), os.path.join(d, 'img')
    os.makedirs(OUT, exist_ok=True); wide, thumb = os.path.join(OUT, eid + '_episode.mp4'), os.path.join(OUT, eid + '_thumb.jpg')
    bh_engine.VOICE_PITCH = float(meta.get('voice_pitch', CFG.get('voice_pitch', 1.0))); bh_engine.VOICE_TEMPO = float(meta.get('voice_tempo', 1.0)); vd = voice_ready(eid, ep)
    if not os.path.exists(wide):
        log('render episode'); meta['dur'] = round(bh_engine.render(ep, vd, idir, wide), 1); meta['marks'] = [[round(t), n] for t, n in bh_engine.MARKS]; save(st); log('rendered', meta['dur'], 's')
    if not os.path.exists(thumb): bh_engine.thumbnail(ep, idir, thumb)
    if DRY:
        short = os.path.join(OUT, eid + '_short.mp4')
        if not os.path.exists(short): bh_engine.render(ep, vd, idir, short, fmt='short')
        tag = now().strftime('%H%M')
        meta['test'] = {'video': upload.public_url(wide, f'test_{eid}_{tag}.mp4'), 'short': upload.public_url(short, f'test_{eid}_{tag}_short.mp4'), 'thumb': upload.public_url(thumb, f'test_{eid}_{tag}_thumb.jpg')}
        meta['hold'] = True; save(st); log('DRY RUN: nothing posted. Test files:', json.dumps(meta['test'])); return
    if not upload.yt_enabled(): log('YouTube is not connected; episode kept ready'); return
    up = meta.setdefault('uploads', {}); errors = []
    if not up.get('youtube'):
        up['youtube'] = upload.yt_upload(wide, ep['title'], description(ep, marks=meta.get('marks')), tags(ep), thumb, CFG.get('privacy', 'public')); save(st); log('YouTube', up['youtube'])
    def extra(name, fn):
        try: fn(); log('ok:', name)
        except Exception as e: log('failed (ignored):', name, str(e)[:200])
    if 'extras' not in meta:
        extra('playlist', lambda: upload.yt_add_to_playlist(st.setdefault('playlist', upload.yt_playlist(CFG.get('channel_name', 'ভয়ের মানচিত্র') + ' — সব কাহিনি', 'পৃথিবীর সত্যিকারের রহস্য আর ভৌতিক ঘটনা, বাংলায়।')), up['youtube']))
        extra('comment', lambda: upload.yt_comment(up['youtube'], ep.get('comment_q', '') + '\nকমেন্টে জানান 👇 নতুন রহস্য পেতে সাবস্ক্রাইব করে রাখুন।'))
        meta['extras'] = True; save(st)
    if CFG.get('facebook', True) and upload.fb_enabled() and not up.get('facebook'):
        try:
            url = upload.public_url(wide, f'ep_{eid}.mp4'); up['facebook'] = upload.fb_video(wide, ep['title'], description(ep, up['youtube']), url); log('Facebook', up['facebook'])
        except Exception as e:
            errors.append('facebook: ' + str(e)[:200]); log('Facebook failed:', e)
            try: up['facebook'] = upload.fb_link(ep['title'] + '\n\n' + ep.get('description', ''), f"https://youtu.be/{up['youtube']}")
            except Exception as e2: log('Facebook link failed too (ignored):', str(e2)[:150])
    meta.update(stage='done', done=now().isoformat(), errors=errors); st['current'] = None; st['last_published'] = now().isoformat()
    st.setdefault('shorts', []).append({'eid': eid, 'after': (now() + datetime.timedelta(hours=CFG.get('short_after_hours', 3))).isoformat()}); save(st)
    log('episode published', eid)

def stage_short(st):
    q = st.get('shorts') or []
    if not q or q[0]['after'] > now().isoformat() or not upload.yt_enabled(): return False
    it = q[0]; eid = it['eid']; d = edir(eid); ep = script(eid); os.makedirs(OUT, exist_ok=True); out = os.path.join(OUT, eid + '_short.mp4')
    bh_engine.VOICE_PITCH = float(st['episodes'].get(eid, {}).get('voice_pitch', CFG.get('voice_pitch', 1.0))); bh_engine.VOICE_TEMPO = float(st['episodes'].get(eid, {}).get('voice_tempo', 1.0))
    if not os.path.exists(out): log('render short'); bh_engine.render(ep, voice_ready(eid, ep), os.path.join(d, 'img'), out, fmt='short')
    full = (st['episodes'].get(eid, {}).get('uploads') or {}).get('youtube'); up = it.setdefault('uploads', {})
    try:
        if not up.get('youtube'):
            up['youtube'] = upload.yt_upload(out, (ep.get('short_title') or ep['title'])[:88] + ' #Shorts', description(ep, full), tags(ep), None, CFG.get('privacy', 'public')); save(st)
            if full:
                try: upload.yt_comment(up['youtube'], f"পুরো ঘটনা দেখুন 👉 https://youtu.be/{full}")
                except Exception as e: log('short comment failed (ignored):', str(e)[:150])
        if CFG.get('facebook', True) and upload.fb_enabled() and not up.get('facebook'):
            try: up['facebook'] = upload.fb_reel(out, (ep.get('short_title') or ep['title']) + '\n' + description(ep, full))
            except Exception as e: log('reel failed (ignored):', str(e)[:200])
    except Exception as e:
        it['tries'] = it.get('tries', 0) + 1; save(st)
        if it['tries'] < 3: raise
        log('short keeps failing, skipping:', str(e)[:200])
    q.pop(0); st.setdefault('shorts_done', []).append(it); st['shorts_done'] = st['shorts_done'][-40:]
    for sub in ('voice', 'img'): shutil.rmtree(os.path.join(d, sub), ignore_errors=True)     # keep the repo small
    save(st); log('short published', eid); return True

def main():
    st = load(); log('Bangla text shaping (raqm):', bh_engine.RAQM); short = False
    try: short = stage_short(st)                                       # a Short that is due never waits for the episode in progress
    except Exception: traceback.print_exc(); log('the Short failed this time; it is tried again on a later run')
    try:
        eid = st.get('current'); blocked = st.get('blocked_until', '') > now().isoformat() and not (FORCE or DRY)
        if eid and FORCE and st['episodes'][eid].get('hold'): st['episodes'][eid]['hold'] = False; log('approved: the waiting episode will be published'); save(st)
        if eid and DRY and st['episodes'][eid]['stage'] == 'render': st['episodes'][eid]['stage'] = 'voice'    # a test run checks everything again
        if blocked: log('waiting for the free allowance until', st['blocked_until'][:16]); save(st); return 0
        if not eid and (FORCE or DRY or due(st)): eid = stage_script(st)
        if eid:
            stg = st['episodes'][eid]['stage']
            if stg == 'voice': stage_voice(st, eid); stg = 'images'
            if stg == 'images': stage_images(st, eid); stg = 'render'
            if stg == 'render':
                m = st['episodes'][eid]
                if m.get('hold') and not (FORCE or DRY):
                    if m.get('test'): log('test episode is waiting for approval; run with force=true to publish it')
                    else: stage_publish(st, eid, DRY=True)                # first make the test files, then wait
                else: stage_publish(st, eid)
            st.pop('blocked_until', None)
        elif not short: log('nothing to do right now')
        save(st); return 0
    except (gemini.QuotaExhausted, bh_images.ImagesUnavailable) as e:
        log('free allowance used up or service missing; will continue on a later run:', str(e)[:600])
        st['blocked_until'] = (next_reset() if 'PerDay' in str(e) else now() + datetime.timedelta(hours=2)).isoformat(); save(st); return 0
    except Exception:
        traceback.print_exc(); eid = st.get('current')
        if eid and eid in st['episodes']:
            m = st['episodes'][eid]; m['fails'] = m.get('fails', 0) + 1
            if m['fails'] >= 6: log('episode keeps failing, skipping it:', eid); m['stage'] = 'failed'; st['current'] = None
        save(st); return 1

if __name__ == '__main__':
    sys.exit(main())
