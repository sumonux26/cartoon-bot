"""Upload to YouTube (Data API v3, OAuth refresh token) and a Facebook Page (Graph API, Page token)."""
import os, json, time, socket, requests
import urllib3.util.connection as _uc
_uc.allowed_gai_family = lambda: socket.AF_INET  # force IPv4: big uploads to Facebook stall over the runner's IPv6 path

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

def _fb_handle(path, tok):
    """Meta resumable upload API -> file handle (resumes after network hiccups)"""
    app = requests.get(f'{GRAPH}/app', params={'access_token': tok}, timeout=60).json()['id']
    size = os.path.getsize(path)
    r = requests.post(f'{GRAPH}/{app}/uploads', params={'file_name': os.path.basename(path), 'file_length': size,
                      'file_type': 'video/mp4', 'access_token': tok}, timeout=60)
    if r.status_code != 200: raise RuntimeError(f'FB upload session {r.status_code}: ' + r.text[:300])
    sess = r.json()['id']; url = f'{GRAPH}/{sess}'
    off = 0
    for k in range(5):
        with open(path, 'rb') as f:
            f.seek(off)
            u = requests.post(url, headers={'Authorization': f'OAuth {tok}', 'file_offset': str(off)}, data=f, timeout=(30, 600))
        if u.status_code == 200 and u.json().get('h'): return u.json()['h']
        time.sleep(20 * (k + 1))
        g = requests.get(url, headers={'Authorization': f'OAuth {tok}'}, timeout=60)
        if g.status_code == 200: off = int(g.json().get('file_offset', off))
    raise RuntimeError(f'FB resumable upload {u.status_code}: ' + u.text[:300])

def _fb_chunked(path, tok, pid):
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
                                  files={'video_file_chunk': ('chunk', chunk, 'application/octet-stream')}, timeout=(30, 600))
                if t.status_code == 200: break
                time.sleep(30 * (k + 1))
            if t.status_code != 200: raise RuntimeError(f'FB video transfer {t.status_code}: ' + t.text[:400])
            tj = t.json(); start, end = int(tj['start_offset']), int(tj['end_offset'])
    return sess, vid

def _gh():
    tok, repo = os.environ.get('GH_TOKEN'), os.environ.get('GITHUB_REPOSITORY')
    if not (tok and repo): raise RuntimeError('GH_TOKEN/GITHUB_REPOSITORY missing')
    return repo, {'Authorization': f'Bearer {tok}', 'Accept': 'application/vnd.github+json'}

def public_url(path):
    """Uploads from the GitHub runner to Facebook are extremely slow, so the (public anyway) video is put on a
    release of this public repo and Facebook fetches it itself."""
    repo, h = _gh()
    r = requests.get(f'https://api.github.com/repos/{repo}/releases/tags/media', headers=h, timeout=30)
    if r.status_code == 404:
        r = requests.post(f'https://api.github.com/repos/{repo}/releases', headers=h, timeout=30,
                          json={'tag_name': 'media', 'name': 'media (temporary video files for Facebook)', 'body': 'auto'})
    r.raise_for_status(); rel = r.json()
    for a in rel.get('assets', []):  # keep the release small: drop files older than 3 days
        if a['created_at'] < time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() - 3 * 86400)):
            requests.delete(a['url'], headers=h, timeout=30)
    name = f"{int(time.time())}_{os.path.basename(path)}"
    with open(path, 'rb') as f:
        u = requests.post(rel['upload_url'].split('{')[0], params={'name': name}, data=f, timeout=(30, 900),
                          headers=dict(h, **{'Content-Type': 'video/mp4'}))
    if u.status_code not in (200, 201): raise RuntimeError(f'release upload {u.status_code}: ' + u.text[:200])
    return u.json()['browser_download_url']

def fb_video(path, title, description):
    pid, tok = os.environ['FB_PAGE_ID'], os.environ['FB_PAGE_TOKEN']
    meta = {'access_token': tok, 'title': title[:250], 'description': description[:5000], 'published': 'true'}
    try:
        url = public_url(path)
        for u_ in (url, requests.head(url, allow_redirects=False, timeout=30).headers.get('Location')):
            if not u_: continue
            r = requests.post(f'{GRAPHV}/{pid}/videos', data=dict(meta, file_url=u_), timeout=(30, 600))
            if r.status_code == 200 and r.json().get('id'): return r.json()['id']
            print('FB file_url failed:', r.status_code, r.text[:300], flush=True)
    except Exception as e:
        print('FB file_url path failed:', str(e)[:300], flush=True)
    try:
        h = _fb_handle(path, tok)
        r = requests.post(f'{GRAPHV}/{pid}/videos', data=dict(meta, fbuploader_video_file_chunk=h), timeout=600)
        if r.status_code == 200: return r.json().get('id', 'ok')
        print('FB publish via handle failed:', r.status_code, r.text[:300], flush=True)
    except Exception as e:
        print('FB resumable path failed, trying chunked:', str(e)[:300], flush=True)
    sess, vid = _fb_chunked(path, tok, pid)
    fin = requests.post(f'{GRAPHV}/{pid}/videos', data=dict(meta, upload_phase='finish', upload_session_id=sess), timeout=300)
    if fin.status_code != 200: raise RuntimeError(f'FB video finish {fin.status_code}: ' + fin.text[:400])
    return vid or fin.json().get('id', 'ok')

def fb_reel(path, description):
    pid, tok = os.environ['FB_PAGE_ID'], os.environ['FB_PAGE_TOKEN']
    r = requests.post(f'{GRAPH}/{pid}/video_reels', data={'upload_phase': 'start', 'access_token': tok}, timeout=60)
    if r.status_code != 200: raise RuntimeError(f'FB reel start {r.status_code}: ' + r.text[:400])
    vid = r.json()['video_id']
    u = None
    try:
        u = requests.post(f'https://rupload.facebook.com/video-upload/v21.0/{vid}',
                          headers={'Authorization': f'OAuth {tok}', 'file_url': public_url(path)}, timeout=(30, 600))
    except Exception as e:
        print('FB reel file_url failed:', str(e)[:200], flush=True)
    if u is None or u.status_code != 200:
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            u = requests.post(f'https://rupload.facebook.com/video-upload/v21.0/{vid}',
                              headers={'Authorization': f'OAuth {tok}', 'offset': '0', 'file_size': str(size)}, data=f, timeout=(30, 900))
    if u.status_code != 200: raise RuntimeError(f'FB reel upload {u.status_code}: ' + u.text[:400])
    fin = requests.post(f'{GRAPH}/{pid}/video_reels', data={'access_token': tok, 'video_id': vid, 'upload_phase': 'finish',
                                                         'video_state': 'PUBLISHED', 'description': description[:2000]}, timeout=120)
    if fin.status_code != 200: raise RuntimeError(f'FB reel finish {fin.status_code}: ' + fin.text[:400])
    return vid
