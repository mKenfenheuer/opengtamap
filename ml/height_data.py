#!/usr/bin/env python3
"""The inputs and the answer of the height model, for the whole map.

    python3 ml/height_data.py OUT_DIR [--elevation source/gtadb-elevation/elevation.bin]

GTADB's elevation grid (source/gtadb-elevation/elevation.bin, from
map.gtadb.org's 3D view) holds a height every 10 m, from the sea bed (-300 m)
to Mount Kalaga (403 m): 1485 x 1997 unsigned 16-bit values, row 0 in the
north, height = value * 0.0108147 - 303.10 m, 0 = no value (open sea far
out). Value (col, row) lies at X = 10 (col - 1075), Y = 10 (1075 - row).

Everything is written on one grid of 2 m per pixel, 5 x 5 pixels to each
grid cell, so that averaging 5 x 5 pixels gives exactly the grid:

    day.png      the official map (GTADB "day", level 5, 1 m/px, averaged)
    yanis.png    the Yanis V18 community map (level 5), same grid
    height.npy   float32 heights of the grid, metres, NaN where no value
    grid.json    origin and size: X0, Y1 (upper-left corner, metres), px = 2
"""
import argparse, json, os
import cv2, numpy as np

TILES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'source', 'gtadb', 'maps', 'tiles', '6')
W, H, ZERO, STEP = 1485, 1997, 1075, 10.0
SCALE, OFFSET = 0.010814713959581938, -303.1033271360121


def heights(path):
    v = np.fromfile(path, '<u2').reshape(H, W)
    h = (v * SCALE + OFFSET).astype(np.float32)
    h[v == 0] = np.nan
    return h


def level5(style, x0, y1, w, h):
    """The map `style` at 1 m/px: w x h pixels from in-game (x0, y1), the upper-left corner."""
    ox, oy = int(round(x0 + 16384)), int(round(16384 - y1))       # level 5: 128 tiles of 256 m, origin (-16384, 16384)
    out = np.zeros((h, w, 3), np.uint8)
    for r in range(oy // 256, (oy + h - 1) // 256 + 1):
        for c in range(ox // 256, (ox + w - 1) // 256 + 1):
            f = f'{TILES}/{style}/5/5,{r},{c}.jpg'
            if not os.path.exists(f): continue
            t = cv2.imread(f)
            ty0, tx0 = r * 256 - oy, c * 256 - ox
            a0, b0 = max(ty0, 0), max(tx0, 0); a1, b1 = min(ty0 + 256, h), min(tx0 + 256, w)
            out[a0:a1, b0:b1] = t[a0 - ty0:a1 - ty0, b0 - tx0:b1 - tx0]
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--elevation', default='source/gtadb-elevation/elevation.bin')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h = heights(a.elevation)
    X0, Y1 = (0 - ZERO) * STEP - STEP / 2, ZERO * STEP + STEP / 2      # the grid's upper-left corner
    w1, h1 = int(W * STEP), int(H * STEP)                              # metres = pixels at level 5
    for style, name in (('day', 'day'), ('yanis,18', 'yanis')):
        img = level5(style, X0, Y1, w1, h1)
        img = cv2.resize(img, (w1 // 2, h1 // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'{a.out}/{name}.png', img)
        print(name, img.shape, flush=True)
    np.save(f'{a.out}/height.npy', h)
    json.dump({'X0': X0, 'Y1': Y1, 'px': 2.0, 'width': W * 5, 'height': H * 5, 'cell': 5}, open(f'{a.out}/grid.json', 'w'))
    print('height', h.shape, 'valid', float(np.isfinite(h).mean()))
