#!/usr/bin/env python3
"""Removes the text, road shields and poster furniture from the Leonida poster.

    python3 tools/clean_poster.py [--ocr build/ocr.jsonl] [--out build/poster-clean.jpg]

Needs torch, opencv-python-headless, numpy, and the LaMa inpainting model
(big-lama.pt, TorchScript, from github.com/enesmsahin/simple-lama-inpainting
releases) at build/models/big-lama.pt.

The result is a tracing background without labels, so the editor shows the
geography alone and the auto-tracer sees roads that are no longer cut by
lettering. It is still Rockstar's artwork with holes filled in, so it stays in
build/ with everything else that must not ship.

How it works. OCR boxes say where text is (tools/ocr.swift). Inside each
box, the letters themselves are found by colour: white, yellow and navy fills
and the dark outline around them. Only those pixels, grown by a few pixels for
the anti-aliased edge and the drop shadow, are masked, so the road or
coastline between two letters survives and anchors the reconstruction. Road
shields are masked whole, as are the legend, compass, seal and title. LaMa
then fills the mask in overlapping tiles at full resolution; each tile only
contributes its inner part, so no seam lands where the model saw an edge.
"""
import argparse, json, os, sys, time
import cv2, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--poster', default=os.path.join(ROOT, 'source', 'Leonida_Map_Poster_Printable.jpg'))
ap.add_argument('--ocr', default=[os.path.join(ROOT, 'build', 'ocr.jsonl')], nargs='+')
ap.add_argument('--model', default=os.path.join(ROOT, 'build', 'models', 'big-lama.pt'))
ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'poster-clean.jpg'))
ap.add_argument('--mask-out', default=os.path.join(ROOT, 'build', 'poster-mask.png'))
ap.add_argument('--tile', type=int, default=1024)
ap.add_argument('--big', type=float, default=85, help='labels at least this tall (px) are masked by outline, smaller ones by box')
ap.add_argument('--no-furniture', action='store_true', help='second pass on an already cleaned poster')
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
args = ap.parse_args()

img = cv2.imread(args.poster)
H, W = img.shape[:2]
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
# Big labels (county names, about 130 px tall) cross whole city districts, and
# masking their box would hand LaMa a block of streets to invent. For those the
# mask follows the letters: their dark outline and drop shadow, grown by about
# half a stroke width to cover the white interior. Everything smaller is
# masked as its whole box, which LaMa fills convincingly and which also
# catches the thin italic water names that have no outline to anchor on.
outline = (v < 115) & (s < 170)
BIG = args.big

mask = np.zeros((H, W), np.uint8)
ocr = []
for path in args.ocr:
    ocr += [json.loads(l) for l in open(path)]
shields = big = 0
for d in ocr:
    t = d['text'].strip()
    x0, y0, x1, y1 = d['x'], d['y'], d['x'] + d['w'], d['y'] + d['h']
    if t.isdigit() or t.upper() in ('INTERSTATE', 'COUNTY', 'DALE', 'US', 'STATE', 'TOLL') or len(t) <= 3 and any(c.isdigit() for c in t):
        # a route shield: the number is only part of it, the badge around it is
        # about half the digit height further out on every side
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(d['w'], d['h']) * 0.5 + 0.55 * d['h']
        cv2.rectangle(mask, (int(cx - r), int(cy - r * 1.1)), (int(cx + r), int(cy + r * 1.1)), 1, -1)
        shields += 1
        continue
    pad = (0.2 if d['h'] >= BIG else 0.18) * d['h'] + 3
    bx0, by0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    bx1, by1 = min(W, int(x1 + pad)), min(H, int(y1 + pad))
    if d['h'] < BIG:
        mask[by0:by1, bx0:bx1] = 1
        continue
    big += 1
    grow = int(0.13 * d['h'])
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    mask[by0:by1, bx0:bx1] |= cv2.dilate(outline[by0:by1, bx0:bx1].astype(np.uint8), k)

# Furniture on the open sea (legend, compass, seal, title), in poster pixels of
# Leonida_Map_Poster_Printable.jpg. Too large for LaMa, which turns areas this
# size into coloured fog; the sea there is a smooth gradient, so a smooth fill
# from the surrounding water after the model has run is closer to the truth.
furniture = np.zeros((H, W), np.uint8)
if not args.no_furniture:
    for x0, y0, x1, y1 in [(430, 380, 1365, 1525), (3880, 6840, 5270, 7410)]:
        cv2.rectangle(furniture, (x0, y0), (x1, y1), 1, -1)
    for cx, cy, r in [(964, 5540, 250), (4566, 6495, 480)]:
        cv2.circle(furniture, (cx, cy), r, 1, -1)
    mask[furniture.astype(bool)] = 0
# a final grow so no anti-aliased fringe is left at the mask edge
mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
cv2.imwrite(args.mask_out, np.maximum(mask, furniture) * 255)
print(f'mask: {len(ocr)} OCR boxes ({big} big labels, {shields} shields), {mask.mean() * 100:.2f}% of the poster', file=sys.stderr)

model = torch.jit.load(args.model, map_location='cpu').eval()
dev = torch.device(args.device)
try:
    model = model.to(dev)
    with torch.inference_mode():
        model(torch.zeros(1, 3, 64, 64, device=dev), torch.zeros(1, 1, 64, 64, device=dev))
except Exception as e:  # FFT ops the model needs are not on every backend
    print(f'{args.device} failed ({type(e).__name__}), using cpu', file=sys.stderr)
    dev = torch.device('cpu'); model = model.to(dev)

T, O = args.tile, args.tile // 4           # tile size and overlap
out = img.copy()
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
ys = list(range(0, max(1, H - O), T - O)); xs = list(range(0, max(1, W - O), T - O))
todo = [(y, x) for y in ys for x in xs if mask[y:y + T, x:x + T].any()]
t0 = time.time()
for i, (y, x) in enumerate(todo):
    y1, x1 = min(H, y + T), min(W, x + T)
    tile = rgb[y:y1, x:x1]; m = mask[y:y1, x:x1]
    ph, pw = (-tile.shape[0]) % 8, (-tile.shape[1]) % 8
    tile_p = np.pad(tile, ((0, ph), (0, pw), (0, 0)), mode='reflect')
    m_p = np.pad(m, ((0, ph), (0, pw)), mode='constant')
    with torch.inference_mode():
        it = torch.from_numpy(tile_p).permute(2, 0, 1)[None].float().div(255).to(dev)
        mt = torch.from_numpy(m_p)[None, None].float().to(dev)
        res = model(it, mt)[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
    res = cv2.cvtColor(res[:tile.shape[0], :tile.shape[1]], cv2.COLOR_RGB2BGR)
    # keep the inner part of the tile, except at the poster edge
    iy0 = 0 if y == 0 else O // 2; ix0 = 0 if x == 0 else O // 2
    iy1 = tile.shape[0] if y1 == H else tile.shape[0] - O // 2
    ix1 = tile.shape[1] if x1 == W else tile.shape[1] - O // 2
    sub = (slice(y + iy0, y + iy1), slice(x + ix0, x + ix1))
    sel = mask[sub].astype(bool)
    out[sub][sel] = res[iy0:iy1, ix0:ix1][sel]
    print(f'\rtile {i + 1}/{len(todo)}  {time.time() - t0:.0f}s', end='', file=sys.stderr)
print(file=sys.stderr)
if furniture.any():
    small = cv2.resize(out, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    fm = cv2.resize(furniture, (W // 8, H // 8), interpolation=cv2.INTER_NEAREST)
    fm = cv2.dilate(fm, np.ones((5, 5), np.uint8))
    filled = cv2.resize(cv2.inpaint(small, fm, 12, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC)
    filled = cv2.GaussianBlur(filled, (0, 0), 6)
    # feather the edge over 40 px so the fill does not show as a shape
    alpha = cv2.GaussianBlur(cv2.dilate(furniture, np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 12)[..., None]
    out = (out * (1 - alpha) + filled * alpha).astype(np.uint8)
cv2.imwrite(args.out, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f'wrote {args.out}', file=sys.stderr)
