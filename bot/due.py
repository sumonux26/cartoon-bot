"""Tiny pre-check (standard library only): print work=yes if there is anything to do in this run."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schedule
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
cfg = json.load(open(os.path.join(root, 'config.json')))
p = os.path.join(root, 'state', 'state.json')
st = json.load(open(p)) if os.path.exists(p) else {}
bd = schedule.bd_now()
h0, h1 = cfg.get('post_hours_bd', [0, 24])
window = h0 <= bd.hour < h1
work = '--force' in sys.argv or bool(st.get('current')) or schedule.episode_due(st, cfg)
for m in (st.get('episodes') or {}).values():
    up = m.get('uploads') or {}
    if m.get('stage') == 'done' and up.get('youtube') and not up.get('facebook') and m.get('fb_retry', 0) < 2 and not st.get('short_queue'):
        work = True
cnt = st.get('shorts_today') or {}
n_today = cnt.get('n', 0) if cnt.get('day') == bd.date().isoformat() else 0
import datetime
gap_ok = True
if st.get('last_short_at'):
    gap_ok = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(st['last_short_at'])).total_seconds() >= cfg.get('short_gap_hours', 3) * 3600
if window and st.get('short_queue') and n_today < cfg.get('max_shorts_per_day', 3) and gap_ok:
    work = True
if window and schedule.compilation_due(st, cfg):
    work = True
print('work=' + ('yes' if work else 'no'))
