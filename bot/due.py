"""Tiny pre-check (no dependencies): print work=yes if there is anything to do in this run."""
import json, os, sys, datetime
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
cfg = json.load(open(os.path.join(root, 'config.json')))
p = os.path.join(root, 'state', 'state.json')
st = json.load(open(p)) if os.path.exists(p) else {}
bd = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=6)))
h0, h1 = cfg.get('post_hours_bd', [18, 23])
window = h0 <= bd.hour < h1
work = False
if '--force' in sys.argv or st.get('current') or not st.get('last_published'):
    work = True
else:
    last = datetime.datetime.fromisoformat(st['last_published'])
    if (datetime.datetime.now(datetime.timezone.utc) - last).total_seconds() >= cfg.get('hours_between_episodes', 48) * 3600 - 1800:
        work = True
fb_on = True  # FB secrets are not visible here; run.py checks them
for m in (st.get('episodes') or {}).values():
    up = m.get('uploads') or {}
    if fb_on and m.get('stage') == 'done' and up.get('youtube') and not up.get('facebook') and m.get('fb_retry', 0) < 2 and not st.get('short_queue'):
        work = True
cnt = st.get('shorts_today') or {}
n_today = cnt.get('n', 0) if cnt.get('day') == bd.date().isoformat() else 0
if window and st.get('short_queue') and n_today < cfg.get('max_shorts_per_day', 3):
    work = True
print('work=' + ('yes' if work else 'no'))
