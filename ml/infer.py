#!/usr/bin/env python3
"""Reads the road network off the GTA map with the trained model.

    python3 ml/infer.py tiles  --model MODEL [--area X0,Y0,X1,Y1] [--workers 2]
    python3 ml/infer.py merge  [--area ...] --out build/ml/roads.geojson

`tiles` cuts the GTA map (GTADB level 6, 0.5 m per pixel) into 512 px tiles
that overlap by a quarter, sends each to the model through an
OpenAI-compatible API (base URL in OGM_LLM_URL or build/ml/llm.url, key in
OGM_LLM_KEY or build/ml/llm.key) and keeps every answer in build/ml/answers/, so an
interrupted run carries on where it stopped. Tiles of open sea are skipped.

`merge` turns the answers into one network in in-game metres: of each tile
only the lines in its middle 192 x 192 m are kept (the model sees the
surroundings there, so the edges of a tile are its weakest part), and line
ends that meet across those cores within 3 m become one point.
"""
import argparse, base64, glob, json, math, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import vectorize_gtadb as V

ANSWERS = os.path.join(ROOT, 'build', 'ml', 'answers')
TILE, STEP, PX = 512, 384, 2.0            # px, px, px per metre
CORE = (TILE - STEP) // 2                 # 64 px margin on each side
PROMPT = ("This is a 512 x 512 px tile of the GTA VI map (0.5 m per pixel). Trace every drivable road on it. "
          "Answer with JSON only: {\"roads\": [{\"c\": class, \"p\": [[x, y], ...]}]} in pixel coordinates, "
          "one entry per road, roads that meet share the exact same point. Classes: motorway, motorway_link, "
          "trunk, trunk_link, primary, secondary, tertiary, residential, unclassified, service.")
GRID_X0, GRID_Y1 = -12288, 12288           # the vectoriser's grid corner, in metres


def api_url():
    u = os.environ.get('OGM_LLM_URL')
    if not u: u = open(os.path.join(ROOT, 'build', 'ml', 'llm.url')).read().strip()
    return u.rstrip('/')


def key():
    k = os.environ.get('OGM_LLM_KEY')
    if k: return k
    return open(os.path.join(ROOT, 'build', 'ml', 'llm.key')).read().strip()


def tiles_in(area):
    x0, y0, x1, y1 = area
    step_m = STEP / PX
    for j in range(int(math.floor((GRID_Y1 - y1) / step_m)), int(math.ceil((GRID_Y1 - y0) / step_m)) + 1):
        for i in range(int(math.floor((x0 - GRID_X0) / step_m)), int(math.ceil((x1 - GRID_X0) / step_m)) + 1):
            yield i, j, GRID_X0 + i * step_m - CORE / PX, GRID_Y1 - j * step_m + CORE / PX   # top-left of the tile


def is_sea(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    water = (hsv[..., 0] >= 86) & (hsv[..., 0] <= 106) & (hsv[..., 1] >= 70)
    return water.mean() > 0.985


def ask(model, img):
    import urllib.request
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    body = {'model': model, 'temperature': 0, 'max_tokens': 3000,
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()}},
                {'type': 'text', 'text': PROMPT}]}]}
    req = urllib.request.Request(api_url() + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + key(), 'Content-Type': 'application/json',
                                          'User-Agent': 'opengtamap-infer'})
    for attempt in range(6):
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=600).read())
            return r['choices'][0]['message']['content']
        except Exception as e:  # noqa: BLE001 - retried, then reported
            if getattr(e, 'code', None) == 429 or attempt < 5:
                time.sleep(10 * (attempt + 1)); continue
            raise


def parse(text):
    m = re.search(r'\{.*\}', text or '', re.S)
    if not m: return []
    try: return json.loads(m.group(0)).get('roads', [])
    except ValueError:
        # a cut-off answer: keep the roads that were complete
        out = []
        for r in re.finditer(r'\{"c":"([a-z_]+)","p":(\[\[[\d,\[\]\s]*\]\])\}', text):
            try: out.append({'c': r.group(1), 'p': json.loads(r.group(2))})
            except ValueError: pass
        return out


def run_tiles(a):
    os.makedirs(ANSWERS, exist_ok=True)
    todo = []
    for i, j, X0, Y1 in tiles_in(a.area):
        f = f'{ANSWERS}/{i}_{j}.json'
        if os.path.exists(f): continue
        todo.append((i, j, X0, Y1, f))
    print(f'{len(todo)} tiles to ask', flush=True)

    def one(t):
        i, j, X0, Y1, f = t
        img = V.stitch(X0, Y1, TILE, TILE)
        if is_sea(img):
            json.dump({'sea': True}, open(f, 'w')); return 'sea'
        t0 = time.time(); text = ask(a.model, img)
        json.dump({'X0': X0, 'Y1': Y1, 'text': text, 'seconds': round(time.time() - t0, 1)}, open(f, 'w'))
        return f'{len(parse(text))} roads in {time.time() - t0:.0f}s'
    with ThreadPoolExecutor(a.workers) as ex:
        for n, (t, msg) in enumerate(zip(todo, ex.map(one, todo)), 1):
            print(f'[{n}/{len(todo)}] {t[0]},{t[1]}: {msg}', flush=True)


def run_merge(a):
    from shapely.geometry import LineString, box, mapping
    lines = []
    for f in glob.glob(f'{ANSWERS}/*.json'):
        d = json.load(open(f))
        if d.get('sea'): continue
        X0, Y1 = d['X0'], d['Y1']
        core = box(CORE, CORE, TILE - CORE, TILE - CORE)
        for r in parse(d['text']):
            pts = [p for p in r.get('p', []) if isinstance(p, list) and len(p) == 2]
            if len(pts) < 2: continue
            ln = LineString(pts).intersection(core)
            for part in getattr(ln, 'geoms', [ln]):
                if part.geom_type != 'LineString' or part.length < 2: continue
                world = [(X0 + x / PX, Y1 - y / PX) for x, y in part.coords]
                lines.append((r.get('c', 'residential'), world))
    # ends that meet across tile cores within 3 m become one point
    ends = np.array([p for _, w in lines for p in (w[0], w[-1])])
    if len(ends):
        from scipy.spatial import cKDTree
        t = cKDTree(ends); parent = list(range(len(ends)))
        def root(k):
            while parent[k] != k: parent[k] = parent[parent[k]]; k = parent[k]
            return k
        for p, q in t.query_pairs(3.0): parent[root(p)] = root(q)
        groups = {}
        for k in range(len(ends)): groups.setdefault(root(k), []).append(k)
        snapped = ends.copy()
        for g in groups.values(): snapped[g] = ends[g].mean(0)
        for k, (c, w) in enumerate(lines):
            w[0] = tuple(snapped[2 * k]); w[-1] = tuple(snapped[2 * k + 1])
    M = 111320.0
    feats = [{'type': 'Feature', 'properties': {'highway': c},
              'geometry': {'type': 'LineString', 'coordinates': [[x / M, y / M] for x, y in w]}} for c, w in lines]
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(a.out, 'w'))
    print(f'{len(feats)} road lines -> {a.out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['tiles', 'merge'])
    ap.add_argument('--model')
    ap.add_argument('--area', default='-12288,-10240,5120,12288', help='X0,Y0,X1,Y1 in in-game metres')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'ml', 'roads.geojson'))
    a = ap.parse_args()
    a.area = [float(v) for v in a.area.split(',')]
    run_tiles(a) if a.step == 'tiles' else run_merge(a)
