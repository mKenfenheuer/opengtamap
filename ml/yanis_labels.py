#!/usr/bin/env python3
"""Every label of the Yanis community map, read by OCR.

    python3 ml/yanis_labels.py DATA_DIR OUT.json

DATA_DIR is ml/height_data.py's output (grid.json gives the extent). The
Yanis V18 map is read at full resolution (level 5, 1 m per pixel) in windows
of 1024 m that overlap by 160 m, each enlarged twice, and RapidOCR (the
PaddleOCR models in ONNX, `pip install rapidocr onnxruntime`) finds and
reads the text in it: street names along the roads, district names, transit
stop codes, the numbers in route shields. A label read in two windows is
kept once, with its best reading.

Each label: text, score (0..1), centre x, y in game metres, angle of its
baseline (degrees, counter-clockwise from east, -90..90), length and height
in metres, and its box (four corners).

Route shields are found apart from the text, as the OCR does not see most
of them: Interstate shields by their blue with a red band on top, county roads by
a blue pentagon without it (big blue lettering in the sea passes for one
too, but lies on no road), US and State Road shields as a
white field inside a dark outline (a square for State Roads, which also
carry the outline of Florida in grey, a shield tapering to a point for US
routes). Their number is read on its own. Each shield: kind (I, US, SR, CR),
ref (the number), score, x, y.

The output is {"labels": [...], "shields": [...]}; --what limits the run to
one of them.
"""
import argparse, json, os, re, sys

import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import height_data as HD

WIN, STEP, SCALE = 1024, 864, 2


def shields(eng, im):
    """Route shields in a level-5 image: [(kind, number, score, cx, cy)] in pixels."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    b, g, r = [im[:, :, i].astype(int) for i in range(3)]
    cands = []
    blue = ((b > 110) & (g < 110) & (r < 70)).astype(np.uint8)
    # white digits cut a shield's blue apart: join it again before measuring
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), 8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (18 <= w <= 48 and 14 <= h <= 40 and blue[y:y + h, x:x + w].sum() >= 0.3 * w * h): continue
        band = im[max(y - 8, 0):y + 2, x:x + w].astype(int)          # Interstates carry a red band on top
        red = ((band[:, :, 2] > 130) & (band[:, :, 1] < 100) & (band[:, :, 0] < 100)).sum()
        cands.append(('I', x, y - 6, w, h + 6) if red >= 6 else ('CR', x, y, w, h))   # a blue pentagon without it: a county road
    dark = (gray < 170).astype(np.uint8)
    cnts, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for k, c in enumerate(cnts):
        if hier[0][k][3] < 0: continue
        x, y, w, h = cv2.boundingRect(c)
        if not (20 <= w <= 48 and 22 <= h <= 40 and 0.8 <= w / h <= 1.5): continue
        inner = gray[y + 3:y + h - 3, x + 3:x + w - 3]
        if inner.size == 0 or (inner > 200).mean() < 0.45 or (inner < 120).mean() < 0.06: continue
        box = im[y + 3:y + h - 3, x + 3:x + w - 3].astype(int)
        ink = (inner < 90) & (box.max(2) - box.min(2) < 50)          # black digits, not red or blue letters
        if ink.sum() < 15: continue
        m = np.zeros((h, w), np.uint8); cv2.drawContours(m, [c - [x, y]], -1, 1, -1, offset=(0, 0))
        square = m[h - 4, 3] or m[h - 4, w - 4]          # a square fills its lower corners, a US shield tapers to a point
        cands.append(('SR' if square else 'US', x, y, w, h))
    out = []
    for kind, x, y, w, h in cands:
        crop = im[max(y - 2, 0):y + h + 2, max(x - 2, 0):x + w + 2]
        if kind == 'I': crop = im[y + 10:y + h + 2, max(x - 2, 0):x + w + 2]      # below the red band
        if kind == 'SR': crop = im[y + h // 2 - 2:y + h + 1, x + 2:x + w - 2]      # the number sits in the lower half
        if kind == 'CR': crop = im[y + h // 4:y + h * 3 // 4 + 1, x + 2:x + w - 2]  # between the county's name and COUNTY
        if crop.size == 0: continue
        big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        gb = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        if kind in ('I', 'CR'): gb = 255 - gb                              # white digits on blue
        if kind == 'SR': gb = np.where(gb < 90, gb, 255).astype(np.uint8)       # black digits only, not the grey outline of Florida
        big = cv2.cvtColor(gb, cv2.COLOR_GRAY2BGR)
        big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        r_ = eng(big, use_det=False, use_cls=False, use_rec=True)
        if not r_.txts: continue
        t, s = r_.txts[0].strip(), float(r_.scores[0])
        m = re.fullmatch(r'\D{0,2}(\d{1,3}[A-Z]?)\D{0,2}', t)
        out.append((kind, m.group(1) if m else None, round(s, 2), x + w / 2, y + h / 2, t))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--what', choices=('both', 'text', 'shields'), default='both')
    a = ap.parse_args()
    from rapidocr import RapidOCR
    eng = RapidOCR(params={'Global.log_level': 'error'})
    g = json.load(open(f'{a.data}/grid.json'))
    X0, Y1 = g['X0'], g['Y1']
    W, H = int(g['width'] * g['px']), int(g['height'] * g['px'])
    found, shs = [], []
    n_win = 0
    for oy in range(0, H, STEP):
        for ox in range(0, W, STEP):
            img = HD.level5('yanis,18', X0 + ox, Y1 - oy, WIN, WIN)
            if img.max() == 0 or img.std() < 4: continue           # no tile, or open sea
            n_win += 1
            if a.what != 'text':
                for kind, ref, sc, cx, cy, _ in shields(eng, img):
                    if ref and 4 < cx < WIN - 4 and 4 < cy < WIN - 4:
                        shs.append({'kind': kind, 'ref': ref, 'score': sc, 'x': round(X0 + ox + cx, 1), 'y': round(Y1 - oy - cy, 1)})
            if a.what == 'shields': continue
            r = eng(cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC))
            if r.boxes is None: continue
            for box, txt, sc in zip(r.boxes, r.txts, r.scores):
                b = np.asarray(box, float) / SCALE                     # corners in window pixels
                # corners in game metres: x east, y north
                xy = np.column_stack([X0 + ox + b[:, 0] + 0.5, Y1 - oy - b[:, 1] - 0.5])
                c = xy.mean(0)
                # labels cut by the window edge are read again, whole, in the next window
                if b[:, 0].min() < 4 and ox > 0 or b[:, 1].min() < 4 and oy > 0 \
                   or b[:, 0].max() > WIN - 4 and ox + WIN < W or b[:, 1].max() > WIN - 4 and oy + WIN < H: continue
                v = xy[1] - xy[0]                                      # along the top edge: the reading direction
                ln = float(np.hypot(*v)); ht = float(np.hypot(*(xy[3] - xy[0])))
                ang = float(np.degrees(np.arctan2(v[1], v[0])))
                found.append({'text': txt.strip(), 'score': round(float(sc), 3), 'x': round(float(c[0]), 1), 'y': round(float(c[1]), 1),
                              'angle': round(ang, 1), 'length': round(ln, 1), 'height': round(ht, 1),
                              'box': [[round(float(p), 1) for p in q] for q in xy]})
            if n_win % 20 == 0: print(f'{n_win} windows, {len(found)} labels', flush=True)
    # the overlaps read some labels twice: keep the best reading of each
    found.sort(key=lambda f: -f['score'])
    keep = []
    from scipy.spatial import cKDTree
    pts = np.array([(f['x'], f['y']) for f in found]) if found else np.zeros((0, 2))
    tree = cKDTree(pts) if len(pts) else None
    gone = np.zeros(len(found), bool)
    for i, f in enumerate(found):
        if gone[i]: continue
        keep.append(f)
        for j in tree.query_ball_point(pts[i], max(6.0, f['length'] / 3)):
            da = abs(found[j]['angle'] - f['angle']) % 180
            if j != i and (found[j]['text'] == f['text'] or min(da, 180 - da) < 15): gone[j] = True
    shs.sort(key=lambda f: -f['score']); one = []
    for f in shs:                                          # read twice in the overlap: once
        if not any(abs(f['x'] - o['x']) < 8 and abs(f['y'] - o['y']) < 8 for o in one): one.append(f)
    json.dump({'labels': keep, 'shields': one}, open(a.out, 'w'), indent=0)
    print(f'{n_win} windows: {len(keep)} labels, {len(one)} shields -> {a.out}')


if __name__ == '__main__':
    main()
