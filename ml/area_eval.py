#!/usr/bin/env python3
"""How well the surface model finds the GTA map's water, on windows it did not train on.

    python3 ml/area_eval.py WEIGHTS WIN_DIR [--skip ml/gta_regions/regions.json] [--out DIR]

WIN_DIR holds the whole-map windows (ml/map_windows.py). Every window not
named in --skip (the GTA regions training used) is read by the model; only
the middle 1536 px count, so a neighbour that went into training overlaps
nothing that is measured.

The reference is the GTA map's water colour (ml/gta_regions.py), without a
2 px seam along every shore. Bridges and piers are drawn over the water in
their own colours, so they are not part of it. Printed per window and in
total:

    found   share of the water the model calls water (also for the windows
            under half water alone, where the open sea does not drown it out)
    false   water the model claims where the map shows none, in m²
    missed  what the model called the water it missed, by class

With --out, WINDOW_cls.png per window, for drawing.
"""
import argparse, glob, json, os, sys
import cv2, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from area_train import model
from area_infer import infer
from gta_regions import water_colour
from make_tiles import CLASSES, C_WATER

CORE = slice(256, 2048 - 256)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('weights'); ap.add_argument('win')
    ap.add_argument('--skip'); ap.add_argument('--out'); ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    skip = {r['window'] for r in json.load(open(a.skip))} if a.skip else set()
    net = model(); net.load_state_dict(torch.load(a.weights, map_location='cpu')); net.eval().cuda()
    if a.out: os.makedirs(a.out, exist_ok=True)
    tot = {'all': [0, 0, 0, np.zeros(len(CLASSES), np.int64)], 'land': [0, 0, 0, np.zeros(len(CLASSES), np.int64)]}
    for path in sorted(glob.glob(f'{a.win}/win_*.png')):
        name = os.path.basename(path)[:-4]
        if name in skip or (a.only and name not in a.only): continue
        img = cv2.imread(path)
        cls, _ = infer(net, img)
        if a.out: cv2.imwrite(f'{a.out}/{name}_cls.png', cls)
        w = water_colour(img)
        k = np.ones((5, 5), np.uint8)
        seam = cv2.dilate(w.astype(np.uint8), k).astype(bool) & ~cv2.erode(w.astype(np.uint8), k).astype(bool)
        wc, c, s = w[CORE, CORE], cls[CORE, CORE], seam[CORE, CORE]
        ref = wc & ~s
        found = int((ref & (c == C_WATER)).sum()); n = int(ref.sum())
        false = int(((c == C_WATER) & ~wc & ~s).sum())
        miss = np.bincount(c[ref & (c != C_WATER)], minlength=len(CLASSES))
        for key in ('all', 'land') if wc.mean() < 0.5 else ('all',):
            t = tot[key]; t[0] += n; t[1] += found; t[2] += false; t[3] += miss
        if n > 2000 or false > 2000:
            print(f'{name}: water {n / 4:.0f} m², found {found / max(n, 1):.3f}, false {false / 4:.0f} m²', flush=True)
    for key, label in (('all', 'all windows'), ('land', 'windows under half water (coasts, lakes, marsh)')):
        w_, f_, x_, m_ = tot[key]
        print(f'TOTAL {label}: water {w_ / 4 / 1e6:.3f} km², found {f_ / max(w_, 1):.4f}, false {x_ / 4 / 1e6:.4f} km²')
        print('  missed water read as: ' + ', '.join(f'{CLASSES[i]} {v / 4 / 1e6:.4f} km²' for i, v in enumerate(m_) if v))


if __name__ == '__main__':
    main()
