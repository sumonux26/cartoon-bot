"""Tiny pre-check (standard library only): print work=yes if this run has anything to do."""
import json, os, sys, datetime
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
cfg = json.load(open(os.path.join(root, 'config.json'))).get('bhoot', {})
p = os.path.join(root, 'state', 'bhoot.json')
st = json.load(open(p)) if os.path.exists(p) else {'episodes': {}}
now = datetime.datetime.now(datetime.timezone.utc); BD = datetime.timezone(datetime.timedelta(hours=6)); bd = now.astimezone(BD)
work = False; q = st.get('shorts') or []; short_due = bool(q and q[0]['after'] <= now.isoformat())
if '--force' in sys.argv or '--dry' in sys.argv: work = True
elif st.get('blocked_until', '') > now.isoformat(): work = False
elif st.get('current'): m = st['episodes'].get(st['current'], {}); work = not (m.get('hold') and m.get('test')) or short_due      # a waiting test episode does not hold back the Short of the previous one
else:
    work = short_due
    h0, h1 = cfg.get('episode_hours_bd', [18, 23])
    if cfg.get('auto', True) and h0 <= bd.hour < h1:
        today = sum(1 for m in st.get('episodes', {}).values() if not m.get('forced') and datetime.datetime.fromisoformat(m['created']).astimezone(BD).date() == bd.date())
        lp = st.get('last_published')
        if today < cfg.get('episodes_per_day', 1) and (not lp or (now - datetime.datetime.fromisoformat(lp)).total_seconds() >= cfg.get('min_hours_between', 6) * 3600): work = True
print('work=' + ('yes' if work else 'no'))
