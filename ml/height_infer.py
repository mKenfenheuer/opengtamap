#!/usr/bin/env python3
"""Runs the height model over the whole map: GTADB's 10 m grid plus the
maps -> a height map of 2 m per pixel.

    python3 ml/height_infer.py MODEL.pt DATA_DIR OUT_DIR [--bicubic]

DATA_DIR is ml/height_data.py's output. Writes OUT_DIR/height2m.npy
(float32 metres, NaN where GTADB has no value: the open sea far out) and
OUT_DIR/height2m_view.jpg (hillshade, water tinted by depth). With
--bicubic the model is left out and the grid only interpolated, for
comparison.

The model works on windows of 512 px (1 km) that overlap by 64 px; each
window's middle is kept.
"""
import argparse, json, os, sys
import cv2, numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from height_train import CELL, HSCALE, to_pixels, model

WIN, PAD = 512, 64


def view(h):
    """Hillshade from the north-west; water blue by depth, land green to brown by height."""
    z = np.nan_to_num(h, nan=-300.0)
    gy, gx = np.gradient(z, 2.0)
    light = np.array([-1.0, -1.0, 1.4]); light /= np.linalg.norm(light)
    n = np.dstack([-gx, gy, np.ones_like(z)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    shade = np.clip(n @ light, 0, 1)
    col = np.zeros(z.shape + (3,), np.float32)
    t = np.clip(z / 300, 0, 1)[..., None]
    col[:] = (1 - t) * np.array([120, 200, 140]) + t * np.array([110, 140, 170])        # BGR: green to brown
    d = np.clip(-z / 40, 0, 1)[..., None]
    water = z < 0
    col[water] = ((1 - d) * np.array([230, 210, 150]) + d * np.array([140, 70, 20]))[water]
    out = col * (0.55 + 0.6 * shade[..., None])
    out[np.isnan(h)] = (60, 40, 20)
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--bicubic', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h = np.load(f'{a.data}/height.npy')
    known = np.isfinite(h)
    # the model wants a coarse height everywhere: unknown cells take their nearest known value
    idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    filled = h[tuple(idx)].astype(np.float32)
    coarse = to_pixels(filled)
    kpx = cv2.resize(known.astype(np.uint8), (h.shape[1] * CELL, h.shape[0] * CELL), interpolation=cv2.INTER_NEAREST)
    if a.bicubic:
        out = coarse
    else:
        import torch
        day = cv2.imread(f'{a.data}/day.png'); yanis = cv2.imread(f'{a.data}/yanis.png')
        net = model(); net.load_state_dict(torch.load(a.model, map_location='cpu')); net = net.cuda().eval()
        Hp, Wp = coarse.shape
        out = np.zeros_like(coarse)
        step = WIN - 2 * PAD
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for r in range(0, Hp, step):
                for c in range(0, Wp, step):
                    r0, c0 = max(r - PAD, 0), max(c - PAD, 0)
                    r1, c1 = min(r0 + WIN, Hp), min(c0 + WIN, Wp)
                    r0, c0 = max(r1 - WIN, 0), max(c1 - WIN, 0)
                    img = np.concatenate([day[r0:r1, c0:c1], yanis[r0:r1, c0:c1]], 2).astype(np.float32) / 255.0 - 0.5
                    x = np.concatenate([img.transpose(2, 0, 1), (coarse[r0:r1, c0:c1] / HSCALE)[None],
                                        np.ones((1, r1 - r0, c1 - c0), np.float32)], 0)
                    pred = (coarse[r0:r1, c0:c1] / HSCALE + net(torch.from_numpy(x)[None].cuda())[0, 0].float().cpu().numpy()) * HSCALE
                    rr0, cc0 = r - r0, c - c0
                    rr1, cc1 = min(rr0 + step, r1 - r0), min(cc0 + step, c1 - c0)
                    out[r:r + (rr1 - rr0), c:c + (cc1 - cc0)] = pred[rr0:rr1, cc0:cc1]
                print(f'row {r // step + 1}/{(Hp + step - 1) // step}', flush=True)
    out = out.astype(np.float32)
    out[kpx == 0] = np.nan
    np.save(f'{a.out}/height2m.npy', out)
    v = view(out)
    cv2.imwrite(f'{a.out}/height2m_view.jpg', cv2.resize(v, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(f'{a.out}/height2m_full.jpg', v, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('done', out.shape, float(np.nanmin(out)), float(np.nanmax(out)))
