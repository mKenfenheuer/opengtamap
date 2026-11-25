#!/usr/bin/env python3
"""Vectorises the official GTA VI map (GTADB "day" tiles) into coloured shapes.

    python3 tools/vectorize_gtadb.py --samples        # nine 512 m test areas -> build/vector-samples/

Needs opencv-python-headless, numpy and vtracer. vtracer's Python bindings
(0.6.15) crash on Python 3.14 as soon as any parameter is passed; use 3.13.

The map is a flat-colour drawing, so it is turned back into shapes rather than
interpreted: every pixel is assigned one colour of a fixed palette, and the
areas of equal colour are traced into polygons with smooth curves (vtracer,
"cutout" mode, so shapes do not overlap). Roads, buildings and the rest are
derived from these shapes afterwards, by colour.

Why each step:
- Edge-preserving smoothing first: the tiles are JPEG, and their 8x8 block
  noise would otherwise become speckles.
- Enlarged 2x with cubic interpolation before the colours are assigned: the
  boundary between two colours then falls between source pixels instead of on
  the pixel staircase, which is what makes the traced edges straight and smooth.
- One palette for the whole map (k-means in Lab over pixels sampled from
  across it), so a colour means the same thing everywhere and can be given a
  class once.
- A 3x3 majority filter on the colour classes: anti-aliasing leaves a one-pixel
  fringe of in-between colours along every edge, which would trace as a thin
  strip of its own around each shape.

The tiles are © GTADB.ORG and contributors, CC BY 4.0 ("GTA VI Map Tiles
(CC BY 4.0) — https://map.gtadb.org").
"""
import argparse, json, math, os, random, subprocess, sys, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'source', 'gtadb', 'maps', 'tiles', '6', 'day', '6')
BUILD = os.path.join(ROOT, 'build')
SEA = (176, 144, 47)
Z, MPPX = 6, 0.5                        # GTADB level 6: 0.5 m per pixel
UP = 2

ONLY = set()
SAMPLES = [
    ('interchange', 'Vice City interchange: stacked ramps', -650, 750),
    ('downtown', 'Downtown Vice City: dense buildings', -637, -150),
    ('ocean-beach', 'Ocean Beach: coast, beach, hotels', 1731, 740),
    ('port', 'Port Vice City: port and industry', 567, -498),
    ('airport', 'Vice City International Airport', -2149, -727),
    ('ambrosia', 'Ambrosia: small town and industry', -2769, 3894),
    ('kalaga', 'Mount Kalaga: forest and hillshade', -3332, 6783),
    ('grassrivers', 'Grassrivers: swamp', -3057, -4756),
    ('key-lento', 'Key Lento: islands and bridges', -2435, -5867),
    ('cloverleaf', 'Vice City: the big four-level interchange', -950, 640),
    ('ic-west', 'Interchange west of Vice City', -2904, 854),
    ('ic-south', 'Interchange south of downtown', -846, -334),
    ('ic-north', 'Interchange north of Vice City', -664, 1872),
    ('ic-gellhorn', 'Interchange at Port Gellhorn', -6442, 3976),
]


def stitch(X0, Y1, w_px, h_px):
    """World rectangle (top-left X0, Y1 in metres) as a z6 image of w x h px."""
    ax, ay = (X0 + 16384) / MPPX, (16384 - Y1) / MPPX
    c0, r0 = int(ax // 256), int(ay // 256)
    c1, r1 = int((ax + w_px) // 256), int((ay + h_px) // 256)
    canvas = np.empty(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 3), np.uint8); canvas[:] = SEA
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            f = f'{SRC}/{Z},{r},{c}.jpg'
            if os.path.exists(f):
                canvas[(r - r0) * 256:(r - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = cv2.imread(f)
    x, y = int(ax - c0 * 256), int(ay - r0 * 256)
    return canvas[y:y + h_px, x:x + w_px]


def prep(img):
    return cv2.bilateralFilter(img, 7, 25, 5)


def palette(n=32, path=os.path.join(BUILD, 'vector-palette.json')):
    """One palette for the whole map.

    Plain k-means over sampled pixels spends its colours where the pixels are:
    the sea alone gets a dozen shades, and dark roofs, rails and outlines merge
    into the ground. So the sea and its shades are left out, the remaining
    pixels are binned by colour, and each bin is weighted by count^0.3, which
    lets a rare colour count almost as much as a common one."""
    if os.path.exists(path):
        return np.array(json.load(open(path))['lab'], np.float32)
    files = os.listdir(SRC); random.seed(6); random.shuffle(files)
    pix = []
    for f in files[:1200]:
        im = prep(cv2.imread(os.path.join(SRC, f)))
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        sea = (hsv[:, 0] >= 88) & (hsv[:, 0] <= 102) & (hsv[:, 1] >= 120)
        keep = lab[~sea]
        if len(keep): pix.append(keep[np.random.RandomState(len(pix)).choice(len(keep), min(len(keep), 2500), replace=False)])
    pix = np.concatenate(pix).astype(np.int32)
    q = pix // 3
    keys, inv, counts = np.unique(q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2], return_inverse=True, return_counts=True)
    centres = np.zeros((len(keys), 3)); np.add.at(centres, inv, pix); centres /= counts[:, None]
    w = counts ** 0.3
    rng = np.random.RandomState(0)
    C = centres[rng.choice(len(centres), n, replace=False, p=w / w.sum())]
    for _ in range(60):                                  # weighted Lloyd iterations
        d = ((centres[:, None, :] - C[None]) ** 2).sum(-1); a = d.argmin(1)
        for k in range(n):
            m = a == k
            if m.any(): C[k] = (centres[m] * w[m, None]).sum(0) / w[m].sum()
    # the sea is left to the classifier: add its two main shades back explicitly
    sea_bgr = np.uint8([[[176, 144, 47], [196, 168, 82]]])
    C = np.vstack([C, cv2.cvtColor(sea_bgr, cv2.COLOR_BGR2LAB)[0].astype(float)])
    C = C[np.argsort(C[:, 0])].astype(np.float32)
    bgr = cv2.cvtColor(C.astype(np.uint8)[None], cv2.COLOR_LAB2BGR)[0]
    json.dump({'lab': C.tolist(), 'rgb': bgr[:, ::-1].tolist()}, open(path, 'w'), indent=1)
    return C


def quantize(img, pal):
    up = cv2.resize(prep(img), None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    lbl = np.empty(len(lab), np.uint8)
    for i in range(0, len(lab), 1 << 20):
        lbl[i:i + (1 << 20)] = ((lab[i:i + (1 << 20), None, :] - pal[None]) ** 2).sum(-1).argmin(1)
    lbl = lbl.reshape(up.shape[:2])
    # 3x3 majority: the fringe of in-between colours along edges joins a neighbour
    votes = np.stack([cv2.boxFilter((lbl == k).astype(np.float32), -1, (3, 3), normalize=False) for k in range(len(pal))])
    lbl = votes.argmax(0).astype(np.uint8)
    return lbl


def vectorize(lbl, pal, svg_path):
    import vtracer
    bgr = cv2.cvtColor(pal.astype(np.uint8)[None], cv2.COLOR_LAB2BGR)[0]
    png = svg_path[:-4] + '.quant.png'
    cv2.imwrite(png, bgr[lbl])
    vtracer.convert_image_to_svg_py(png, svg_path, colormode='color', hierarchical='cutout', mode='spline',
                                    filter_speckle=16, color_precision=8, layer_difference=1, corner_threshold=60,
                                    length_threshold=4.0, max_iterations=10, splice_threshold=45, path_precision=2)
    os.remove(png)


def family(lab_colours):
    """'green', 'water' or None for each Lab colour."""
    bgr = cv2.cvtColor(np.clip(lab_colours, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0].astype(int)
    out = []
    for h, s, v in hsv:
        if 86 <= h <= 106 and s >= 70: out.append('water')
        elif 35 <= h <= 92 and s >= 30: out.append('green')
        else: out.append(None)
    return out


def greens_reference(path=os.path.join(BUILD, 'vector-greens.json')):
    """The map's two kinds of green, the same in every section.

    Hillshading changes a green's lightness; what separates forest from open
    ground is its hue and saturation. So green pixels sampled from across the
    map are split in two by their chroma (a, b in Lab) alone, and each kind is
    drawn in its mean colour. Water on land gets one colour too."""
    if os.path.exists(path):
        d = json.load(open(path)); return np.array(d['green_lab'], np.float32), np.array(d['water_lab'], np.float32)
    files = os.listdir(SRC); random.seed(9); random.shuffle(files)
    g, w = [], []
    for f in files[:800]:
        lab = cv2.cvtColor(prep(cv2.imread(os.path.join(SRC, f))), cv2.COLOR_BGR2LAB).reshape(-1, 3)[::37].astype(np.float32)
        fam = family(lab)
        g += [x for x, k in zip(lab, fam) if k == 'green']; w += [x for x, k in zip(lab, fam) if k == 'water']
    g = np.array(g, np.float32); w = np.array(w, np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, lbl, _ = cv2.kmeans(g[:, 1:].copy(), 2, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    greens = np.array([g[lbl.ravel() == k].mean(0) for k in range(2)], np.float32)
    # lakes and rivers on land, not the open sea: the lighter half of the water pixels
    water = w[w[:, 0] >= np.median(w[:, 0])].mean(0)[None].astype(np.float32)
    json.dump({'green_lab': greens.tolist(), 'water_lab': water.tolist(),
               'green_rgb': cv2.cvtColor(greens.astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0].tolist(),
               'water_rgb': cv2.cvtColor(water.astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0].tolist()}, open(path, 'w'), indent=1)
    return greens, water


def vectorize_native(img, svg_path, max_colours=32):
    """Each section picks its own colours, at most `max_colours`.

    vtracer cannot cap its colour count: it gives every clustered area its own
    average colour. So the section is reduced to its `max_colours` most
    representative colours first (k-means in Lab over its own pixels, no
    shared palette), and vtracer traces exactly those. Grouping the colours
    into map classes comes afterwards, on the shapes."""
    import vtracer, re
    up = cv2.resize(prep(img), None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.3)
    sample = lab[np.random.RandomState(0).choice(len(lab), min(len(lab), 120000), replace=False)]
    _, _, cent = cv2.kmeans(sample, max_colours, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = np.empty(len(lab), np.uint8)
    for i in range(0, len(lab), 1 << 20):
        lbl[i:i + (1 << 20)] = ((lab[i:i + (1 << 20), None, :] - cent[None]) ** 2).sum(-1).argmin(1)
    # Natural ground keeps only its kind, not its shading: every water tone
    # becomes the one water colour, every green one of the map's two greens.
    # Which green is decided on the hue smoothed over about 15 m, because
    # hillshade shifts a single pixel's hue far enough to flip it; then every
    # green area bounded by roads takes its majority kind when that majority
    # is clear (70 %), so the change of ground follows the roads where it
    # does, and keeps its smooth line where no road marks it.
    from scipy import ndimage as ndi
    greens, water = greens_reference()
    fam = family(cent)
    lbl = lbl.reshape(up.shape[:2])
    for k, f in enumerate(fam):
        if f == 'water': cent[k] = water[0]
    gks = [k for k, f in enumerate(fam) if f == 'green']
    if gks:
        green_px = np.isin(lbl, gks)
        if len(gks) < 2:                                  # room for the second green
            cent = np.vstack([cent, cent[gks[0]][None]]); gks.append(len(cent) - 1)
        L0, L1 = gks[0], gks[1]
        cent[L0], cent[L1] = greens[0], greens[1]
        ab = lab.reshape(up.shape[0], up.shape[1], 3)[..., 1:]
        f = 8
        small = lambda a: cv2.resize(a, (up.shape[1] // f, up.shape[0] // f), interpolation=cv2.INTER_AREA)
        m = small(green_px.astype(np.float32))
        sig = 15 / (MPPX / UP * f)
        num = [cv2.GaussianBlur(small(ab[..., c] * green_px), (0, 0), sig) for c in (0, 1)]
        den = cv2.GaussianBlur(m, (0, 0), sig) + 1e-6
        fld = np.stack([cv2.resize(n_ / den, (up.shape[1], up.shape[0]), interpolation=cv2.INTER_LINEAR) for n_ in num], -1)
        kind = (((fld - greens[1, 1:]) ** 2).sum(-1) < ((fld - greens[0, 1:]) ** 2).sum(-1)).astype(np.uint8)
        comp, n = ndi.label(green_px)
        if n:
            share1 = np.asarray(ndi.mean(kind, comp, index=np.arange(n + 1)))
            s = share1[comp]
            kind = np.where(s >= 0.7, 1, np.where(s <= 0.3, 0, kind)).astype(np.uint8)
        lbl[green_px] = np.where(kind[green_px] == 1, L1, L0)
    bgr = cv2.cvtColor(np.clip(cent, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2BGR)[0]
    png = svg_path[:-4] + '.q.png'; cv2.imwrite(png, bgr[lbl])
    vtracer.convert_image_to_svg_py(png, svg_path, colormode='color', hierarchical='cutout', mode='spline',
                                    filter_speckle=16, color_precision=8, layer_difference=1, corner_threshold=60,
                                    length_threshold=4.0, max_iterations=10, splice_threshold=45, path_precision=2)
    os.remove(png)
    # vtracer re-averages each area's colour slightly while merging small
    # clusters, so the SVG carries hundreds of near-copies of the section's
    # colours; snap every fill back to the nearest of them
    uniq = np.unique(bgr, axis=0)
    pal_rgb = uniq[:, ::-1].astype(int)
    pal_lab = cv2.cvtColor(uniq[None], cv2.COLOR_BGR2LAB)[0].astype(float)
    def snap(m):
        h = m.group(1).lstrip('#'); c = np.uint8([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]])
        l = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        r, g, b = pal_rgb[((pal_lab - l) ** 2).sum(1).argmin()]
        return f'fill="#{r:02X}{g:02X}{b:02X}"'
    s = re.sub(r'fill="(#[0-9A-Fa-f]{6})"', snap, open(svg_path).read())
    open(svg_path, 'w').write(s)
    fills = set(re.findall(r'fill="([^"]+)"', s))
    return max_colours, fills


def samples(out):
    os.makedirs(out, exist_ok=True)
    size = 1024                              # px at z6: 512 m
    rows = []
    for key, title, cx, cy in SAMPLES:
        if ONLY and key not in ONLY: continue
        t = time.time()
        img = stitch(cx - size * MPPX / 2, cy + size * MPPX / 2, size, size)
        cv2.imwrite(f'{out}/{key}.src.png', img)
        ld, fills = vectorize_native(img, f'{out}/{key}.svg')
        subprocess.run(['rsvg-convert', '-w', str(size * UP), '-h', str(size * UP), f'{out}/{key}.svg', '-o', f'{out}/{key}.render.png'], check=True)
        ren = cv2.imread(f'{out}/{key}.render.png')
        src2 = cv2.resize(img, (size * UP, size * UP), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f'{out}/{key}.compare.jpg', np.hstack([cv2.resize(img, (size, size)), cv2.resize(ren, (size, size), interpolation=cv2.INTER_AREA)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        # 4x close-up of the centre 128 m, original | vector
        c0 = size * UP // 2 - 256 // 2 * UP
        cz = lambda a: cv2.resize(a[c0:c0 + 256 * UP, c0:c0 + 256 * UP], (1024, 1024), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f'{out}/{key}.zoom.jpg', np.hstack([cz(src2), cz(ren)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        s = open(f'{out}/{key}.svg').read()
        rows.append((key, title, cx, cy, s.count('<path'), len(s) / 1e6, sorted(fills)))
        print(f'{key:12s} {s.count("<path"):5d} shapes {len(fills):3d} colours {len(s) / 1e6:5.2f} MB svg  {time.time() - t:4.1f}s', flush=True)
    if ONLY: return                             # a partial run keeps the full index page
    with open(f'{out}/index.html', 'w') as f:
        f.write('<!doctype html><meta charset="utf-8"><title>Vector samples</title>'
                '<style>body{font:14px system-ui;margin:20px;background:#1b1d22;color:#ddd}img{max-width:100%;display:block;margin:6px 0 24px}'
                'a{color:#7cc4ff}h2{margin:28px 0 4px}</style><h1>Vectorised official map: samples</h1>'
                '<p>Each sample is 512 × 512 m at GTADB level 6 (0.5 m/px). Left: original tiles. Right: the vector shapes. '
                'The close-up is the centre 128 m at 4×. Open the SVG to zoom without limit. '
                'Map tiles © GTADB.ORG and contributors, CC BY 4.0.</p>')
        for key, title, cx, cy, n, mb, fills in rows:
            chips = ''.join(f'<span title="{c}" style="display:inline-block;width:18px;height:18px;margin:1px;background:{c};border:1px solid #0006"></span>' for c in fills)
            f.write(f'<h2>{title}</h2><p>X {cx}, Y {cy} m · {n} shapes · {len(fills)} colours · {mb:.1f} MB SVG · '
                    f'<a href="{key}.svg">open SVG</a> · <a href="{key}.src.png">original</a></p><div>{chips}</div>'
                    f'<img src="{key}.compare.jpg"><img src="{key}.zoom.jpg">')
    print(f'{out}/index.html')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', action='store_true')
    ap.add_argument('--out', default=os.path.join(BUILD, 'vector-samples'))
    ap.add_argument('--only', nargs='*', default=[])
    a = ap.parse_args()
    ONLY = set(a.only)
    if a.samples: samples(a.out)
    else: ap.print_help()
