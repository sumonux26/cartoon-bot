"""Shared scheduling rules (standard library only, used by due.py and run.py)."""
import datetime
BD = datetime.timezone(datetime.timedelta(hours=6))

def bd_now():
    return datetime.datetime.now(BD)

def in_episode_window(cfg):
    h0, h1 = cfg.get('episode_hours_bd', [18, 24])  # Bangladesh evening: most viewers online
    return h0 <= bd_now().hour < h1

def episodes_today(st):
    today = bd_now().date()
    n = 0
    for m in (st.get('episodes') or {}).values():
        if m.get('catchup'): continue
        try:
            if datetime.datetime.fromisoformat(m['created']).astimezone(BD).date() == today: n += 1
        except Exception:
            pass
    return n

def episode_due(st, cfg):
    if not in_episode_window(cfg): return False
    if episodes_today(st) >= cfg.get('max_episodes_per_day', 2): return False
    if not st.get('last_published'): return True
    last = datetime.datetime.fromisoformat(st['last_published'])
    gap = (datetime.datetime.now(datetime.timezone.utc) - last).total_seconds() / 3600
    return gap >= cfg.get('min_hours_between_episodes', 3.5)

def compilation_due(st, cfg):
    assets = st.get('episode_assets') or []
    last = st.get('last_compilation')
    new = [a for a in assets if not last or a['added'] > last]
    if len(new) < cfg.get('compilation_size', 5): return False
    if not last: return True
    days = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(last)).days
    return days >= cfg.get('compilation_every_days', 7)
