#!/usr/bin/env python3
"""Runs the surface and building model (ml/area_train.py) on GTA map pictures.

    python3 area_infer.py WEIGHTS OUT_DIR IMG.png [IMG.png ...]

Slides 512 px windows over each picture, 128 px apart from the edge of the
last, averages the logits where windows overlap and writes per picture:

    NAME_cls.png    the surface class of every pixel (make_tiles.CLASSES)
    NAME_edge.png   the building-edge probability, 0..255
    NAME_view.jpg   the classes in colour over the picture, for a look
"""
import os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from area_train import model, MEAN, STD, NC, PATCH

PALETTE = np.array([[150, 150, 150], [200, 120, 30], [90, 200, 90], [40, 110, 40], [120, 200, 230],
                    [220, 220, 220], [200, 120, 120], [40, 40, 230], [180, 60, 180]], np.uint8)   # BGR


def infer(net, img, dev='cuda', step=384):
    H, W = img.shape[:2]
    acc = np.zeros((NC + 1, H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    ys = list(range(0, max(1, H - PATCH) + 1, step)); xs = list(range(0, max(1, W - PATCH) + 1, step))
    if ys[-1] != H - PATCH: ys.append(H - PATCH)
    if xs[-1] != W - PATCH: xs.append(W - PATCH)
    # a window counts less towards its edge, where it sees less around a pixel
    w1 = np.minimum(np.arange(PATCH) + 1, PATCH - np.arange(PATCH)).astype(np.float32)
    wgt = np.minimum.outer(w1, w1); wgt /= wgt.max()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mean, std = MEAN.to(dev), STD.to(dev)
    with torch.no_grad():
        for y in ys:
            for x in xs:
                t = torch.from_numpy(rgb[y:y + PATCH, x:x + PATCH].copy()).permute(2, 0, 1)[None].float().to(dev) / 255
                out = net((t - mean) / std)[0].float().cpu().numpy()
                out[:NC] = np.exp(out[:NC] - out[:NC].max(0)); out[:NC] /= out[:NC].sum(0)      # class probabilities
                out[NC] = 1 / (1 + np.exp(-out[NC]))
                acc[:, y:y + PATCH, x:x + PATCH] += out * wgt; cnt[y:y + PATCH, x:x + PATCH] += wgt
    acc /= cnt
    return acc[:NC].argmax(0).astype(np.uint8), (acc[NC] * 255).astype(np.uint8)


if __name__ == '__main__':
    weights, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    net = model(); net.load_state_dict(torch.load(weights, map_location='cpu')); net.eval().cuda()
    for path in sys.argv[3:]:
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        cls, edge = infer(net, img)
        cv2.imwrite(f'{out}/{name}_cls.png', cls); cv2.imwrite(f'{out}/{name}_edge.png', edge)
        view = cv2.addWeighted(img, 0.45, PALETTE[cls], 0.55, 0); view[edge > 127] = (0, 0, 0)
        cv2.imwrite(f'{out}/{name}_view.jpg', view, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(name, np.bincount(cls.ravel(), minlength=NC).tolist(), flush=True)
