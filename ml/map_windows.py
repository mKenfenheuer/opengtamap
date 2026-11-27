#!/usr/bin/env python3
"""Cuts the whole GTA map into the windows the models read.

    python3 ml/map_windows.py OUT_DIR [--tiles DIR]

Every window is 2048 x 2048 px of GTADB level 6 (0.5 m per pixel, 1024 m);
windows lie 1792 px (896 m) apart, so neighbours overlap by 256 px and each
window's core, the middle 1792 px, is what the merge keeps of it. Windows
that are almost all sea (under 2 % land) are left out.

Writes OUT_DIR/win_{i}_{j}.png and OUT_DIR/windows.json:
[{"name": "win_i_j", "X0": metres, "Y1": metres}, ...], X0/Y1 being the
window's upper-left corner in in-game metres.
"""
import argparse, glob, json, os, re, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tools'))
import vectorize_gtadb as V

SIZE, STEP = 2048, 1792
MPPX = 0.5


def land_share(img):
    sea = np.all(np.abs(img.astype(int) - np.array(V.SEA)) < 12, axis=2)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    water = (hsv[..., 0] >= 86) & (hsv[..., 0] <= 106) & (hsv[..., 1] >= 70)
    return 1 - float((sea | water).mean())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--tiles')
    a = ap.parse_args()
    if a.tiles: V.SRC = a.tiles
    rc = [tuple(map(int, re.findall(r'6,(\d+),(\d+)\.jpg', f)[0])) for f in glob.glob(f'{V.SRC}/6,*.jpg')]
    rows = [r for r, _ in rc]; cols = [c for _, c in rc]
    # tile (r, c) covers x from c*256 px, y from r*256 px, origin at (-16384, 16384) m
    X0, X1 = min(cols) * 256 * MPPX - 16384, (max(cols) + 1) * 256 * MPPX - 16384
    Y1, Y0 = 16384 - min(rows) * 256 * MPPX, 16384 - (max(rows) + 1) * 256 * MPPX
    print(f'map: X {X0:.0f}..{X1:.0f}, Y {Y0:.0f}..{Y1:.0f}', flush=True)
    os.makedirs(a.out, exist_ok=True)
    wins = []
    nx = int(np.ceil((X1 - X0 - SIZE * MPPX) / (STEP * MPPX))) + 1
    ny = int(np.ceil((Y1 - Y0 - SIZE * MPPX) / (STEP * MPPX))) + 1
    for j in range(ny):
        for i in range(nx):
            x0 = X0 + i * STEP * MPPX - 128 * MPPX; y1 = Y1 - j * STEP * MPPX + 128 * MPPX
            img = V.stitch(x0, y1, SIZE, SIZE)
            if land_share(img) < 0.02: continue
            name = f'win_{i}_{j}'
            cv2.imwrite(f'{a.out}/{name}.png', img)
            wins.append({'name': name, 'X0': x0, 'Y1': y1})
        print(f'row {j + 1}/{ny}: {len(wins)} windows', flush=True)
    json.dump(wins, open(f'{a.out}/windows.json', 'w'))
    print(len(wins), 'windows ->', a.out)
