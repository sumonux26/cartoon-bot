"""Upload to YouTube (Data API v3, OAuth refresh token) and a Facebook Page (Graph API, Page token)."""
import os, json, time, requests

# ------------------------------------------------------------------ YouTube
def yt_token():
    r = requests.post('https://oauth2.googleapis.com/token', data={
        'client_id': os.environ['YT_CLIENT_ID'], 'client_secret': os.environ['YT_CLIENT_SECRET'],
        'refresh_token': os.environ['YT_REFRESH_TOKEN'], 'grant_type': 'refresh_token'}, timeout=60)
    r.raise_for_status(); return r.json()['access_token']

def yt_enabled():
    return all(os.environ.get(k) for k in ('YT_CLIENT_ID', 'YT_CLIENT_SECRET', 'YT_REFRESH_TOKEN'))

def yt_upload(path, title, description, tags, thumb=None, privacy='public'):
    tok = yt_token()
    meta = {'snippet': {'title': title[:100], 'description': description[:4900], 'tags': tags[:20], 'categoryId': '1', 'defaultLanguage': 'bn', 'defaultAudioLanguage': 'bn'},
            'status': {'privacyStatus': privacy, 'selfDeclaredMadeForKids': False, 'embeddable': True}}
    size = os.path.getsize(path)
    r = requests.post('https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status',
                      headers={'Authorization': f'Bearer {tok}', 'Content-Type': 'application/json; charset=UTF-8',
                               'X-Upload-Content-Type': 'video/mp4', 'X-Upload-Content-Length': str(size)},
                      data=json.dumps(meta), timeout=60)
    if r.status_code != 200: raise RuntimeError(f'YT init {r.status_code}: ' + r.text[:400])
    url = r.headers['Location']
    for attempt in range(5):
        with open(path, 'rb') as f:
            u = requests.put(url, data=f, headers={'Authorization': f'Bearer {tok}', 'Content-Type': 'video/mp4'}, timeout=3600)
        if u.status_code in (200, 201):
            vid = u.json()['id']; break
        if u.status_code == 403 and 'quota' in u.text.lower():
            raise RuntimeError('YouTube quota: ' + u.text[:300])
        time.sleep(20 * (attempt + 1))
    else:
        raise RuntimeError('YouTube upload failed: ' + u.text[:300])
    if thumb and os.path.exists(thumb):
        try:
            with open(thumb, 'rb') as f:
                requests.post(f'https://www.googleapis.com/upload/youtube/v3/thumbnails/set?videoId={vid}',
                              headers={'Authorization': f'Bearer {tok}', 'Content-Type': 'image/jpeg'}, data=f, timeout=120)
        except Exception:
            pass  # custom thumbnails need a verified channel; not fatal
    return vid

# ------------------------------------------------------------------ Facebook Page
GRAPH = 'https://graph.facebook.com/v21.0'
GRAPHV = 'https://graph-video.facebook.com/v21.0'

def fb_enabled():
    return all(os.environ.get(k) for k in ('FB_PAGE_ID', 'FB_PAGE_TOKEN'))

def fb_video(path, title, description):
    """chunked (resumable) Page video upload - works for big files, unlike a single POST"""
    pid, tok = os.environ['FB_PAGE_ID'], os.environ['FB_PAGE_TOKEN']
    url = f'{GRAPHV}/{pid}/videos'
    size = os.path.getsize(path)
    r = requests.post(url, data={'access_token': tok, 'upload_phase': 'start', 'file_size': str(size)}, timeout=120)
    if r.status_code != 200: raise RuntimeError(f'FB video start {r.status_code}: ' + r.text[:400])
    j = r.json(); sess, vid = j['upload_session_id'], j.get('video_id')
    start, end = int(j['start_offset']), int(j['end_offset'])
    with open(path, 'rb') as f:
        while start < end:
            f.seek(start); chunk = f.read(end - start)
            for k in range(4):
                t = requests.post(url, data={'access_token': tok, 'upload_phase': 'transfer', 'upload_session_id': sess,
                                             'start_offset': str(start)},
                                  files={'video_file_chunk': ('chunk', chunk, 'application/octet-stream')}, timeout=900)
                if t.status_code == 200: break
                time.sleep(10 * (k + 1))
            if t.status_code != 200: raise RuntimeError(f'FB video transfer {t.status_code}: ' + t.text[:400])
            tj = t.json(); start, end = int(tj['start_offset']), int(tj['end_offset'])
    fin = requests.post(url, data={'access_token': tok, 'upload_phase': 'finish', 'upload_session_id': sess,
                                   'title': title[:250], 'description': description[:5000], 'published': 'true'}, timeout=300)
    if fin.status_code != 200: raise RuntimeError(f'FB video finish {fin.status_code}: ' + fin.text[:400])
    return vid or fin.json().get('id', 'ok')

def fb_reel(path, description):
    pid, tok = os.environ['FB_PAGE_ID'], os.environ['FB_PAGE_TOKEN']
    r = requests.post(f'{GRAPH}/{pid}/video_reels', data={'upload_phase': 'start', 'access_token': tok}, timeout=60)
    if r.status_code != 200: raise RuntimeError(f'FB reel start {r.status_code}: ' + r.text[:400])
    vid = r.json()['video_id']
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        u = requests.post(f'https://rupload.facebook.com/video-upload/v21.0/{vid}',
                          headers={'Authorization': f'OAuth {tok}', 'offset': '0', 'file_size': str(size)}, data=f, timeout=3600)
    if u.status_code != 200: raise RuntimeError(f'FB reel upload {u.status_code}: ' + u.text[:400])
    fin = requests.post(f'{GRAPH}/{pid}/video_reels', data={'access_token': tok, 'video_id': vid, 'upload_phase': 'finish',
                                                         'video_state': 'PUBLISHED', 'description': description[:2000]}, timeout=120)
    if fin.status_code != 200: raise RuntimeError(f'FB reel finish {fin.status_code}: ' + fin.text[:400])
    return vid
