"""Facebook upload diagnostics: makes a small test clip, tries each upload method step by step with timings,
uploads UNPUBLISHED and deletes it afterwards. Prints everything (no secrets)."""
import os, sys, time, subprocess, requests
sys.path.insert(0, os.path.dirname(__file__))
import upload
G, GV = upload.GRAPH, upload.GRAPHV
pid, tok = os.environ['FB_PAGE_ID'], os.environ['FB_PAGE_TOKEN']
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def show(name, r): log(name, r.status_code, r.text[:500].replace(tok, '***'))

path = '/tmp/fbtest.mp4'
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc=size=1280x720:rate=25', '-f', 'lavfi',
                '-i', 'sine=frequency=440', '-t', '8', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', path], check=True)
size = os.path.getsize(path); log('test clip bytes', size)

for old in ['4764833760462807', '1771183353945817', '1169177642167784', '4733987263544068']:  # leftovers from the first test (unpublished)
    show('cleanup ' + old, requests.delete(f'{G}/{old}', params={'access_token': tok}, timeout=30))
show('page', requests.get(f'{G}/{pid}', params={'fields': 'id,name', 'access_token': tok}, timeout=30))
show('perms(debug app)', requests.get(f'{G}/app', params={'access_token': tok}, timeout=30))

# D) Facebook fetches the file from a temporary public URL (no slow upload from the runner)
try:
    t = time.time(); url = upload.public_url(path); log(f'D1 temp url ({time.time()-t:.1f}s)', url)
    for u_ in (url, requests.head(url, allow_redirects=False, timeout=30).headers.get('Location')):
        r = requests.post(f'{GV}/{pid}/videos', data={'access_token': tok, 'file_url': u_, 'title': 'test', 'published': 'false'}, timeout=(30, 300))
        show(f'D2 file_url publish(unpublished) ({time.time()-t:.1f}s)', r)
        if r.status_code == 200: break
except Exception as e:
    log('D failed:', repr(e)[:300])
sys.exit(0)
# A) resumable upload API -> handle
try:
    app = requests.get(f'{G}/app', params={'access_token': tok}, timeout=30).json()['id']
    r = requests.post(f'{G}/{app}/uploads', params={'file_name': 'fbtest.mp4', 'file_length': size, 'file_type': 'video/mp4', 'access_token': tok}, timeout=30)
    show('A1 session', r)
    sess = r.json()['id']; t = time.time()
    with open(path, 'rb') as f:
        u = requests.post(f'{G}/{sess}', headers={'Authorization': f'OAuth {tok}', 'file_offset': '0'}, data=f, timeout=(30, 120))
    show(f'A2 upload ({time.time()-t:.1f}s)', u)
    h = u.json().get('h')
    if h:
        p = requests.post(f'{GV}/{pid}/videos', data={'access_token': tok, 'fbuploader_video_file_chunk': h, 'title': 'test', 'published': 'false'}, timeout=(30, 120))
        show('A3 publish(unpublished)', p)
        vid = p.json().get('id')
        if vid: show('A4 delete', requests.delete(f'{G}/{vid}', params={'access_token': tok}, timeout=30))
except Exception as e:
    log('A failed:', repr(e)[:300])

# B) classic chunked upload
try:
    r = requests.post(f'{GV}/{pid}/videos', data={'access_token': tok, 'upload_phase': 'start', 'file_size': str(size)}, timeout=30)
    show('B1 start', r); j = r.json()
    s_, e_ = int(j['start_offset']), int(j['end_offset']); t = time.time()
    with open(path, 'rb') as f:
        while s_ < e_:
            f.seek(s_); c = f.read(e_ - s_)
            tr = requests.post(f'{GV}/{pid}/videos', data={'access_token': tok, 'upload_phase': 'transfer', 'upload_session_id': j['upload_session_id'], 'start_offset': str(s_)},
                               files={'video_file_chunk': ('c', c, 'application/octet-stream')}, timeout=(30, 120))
            show(f'B2 transfer {s_}-{e_}', tr)
            if tr.status_code != 200: break
            s_, e_ = int(tr.json()['start_offset']), int(tr.json()['end_offset'])
    log(f'B transfer time {time.time()-t:.1f}s')
    fin = requests.post(f'{GV}/{pid}/videos', data={'access_token': tok, 'upload_phase': 'finish', 'upload_session_id': j['upload_session_id'], 'title': 'test', 'published': 'false'}, timeout=(30, 120))
    show('B3 finish(unpublished)', fin)
    if j.get('video_id') and fin.status_code == 200: show('B4 delete', requests.delete(f'{G}/{j["video_id"]}', params={'access_token': tok}, timeout=30))
except Exception as e:
    log('B failed:', repr(e)[:300])

# C) simple single POST (small file)
try:
    with open(path, 'rb') as f:
        r = requests.post(f'{GV}/{pid}/videos', data={'access_token': tok, 'title': 'test', 'published': 'false'}, files={'source': ('t.mp4', f, 'video/mp4')}, timeout=(30, 120))
    show('C simple', r)
    if r.status_code == 200: show('C delete', requests.delete(f'{G}/{r.json()["id"]}', params={'access_token': tok}, timeout=30))
except Exception as e:
    log('C failed:', repr(e)[:300])
