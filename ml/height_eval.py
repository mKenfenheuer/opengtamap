#!/usr/bin/env python3
"""Height model against bicubic interpolation on the held-out blocks, split
by what lies there: land, shallow water (0 to -20 m), deep water.

    python3 ml/height_eval.py MODEL.pt DATA_DIR [--factor 4]
"""
import argparse, sys, os
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import height_train as T

ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('data'); ap.add_argument('--factor', type=int, default=4)
a = ap.parse_args()
va = T.Data(a.data, True, 400, seed=3)
va.spots = [(r, c, a.factor) for r, c, _ in va.spots]
net = T.model(); net.load_state_dict(torch.load(a.model, map_location='cpu')); net = net.cuda().eval()
acc = {k: [0.0, 0.0, 0] for k in ('land', 'shallow', 'deep', 'all')}
with torch.no_grad():
    for k in range(0, len(va), 12):
        xs, cs, ys = zip(*[va[i] for i in range(k, min(k + 12, len(va)))])
        x, coarse, y = torch.stack(xs).cuda(), torch.stack(cs).cuda(), torch.stack(ys).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            pred = T.predict(net, x, coarse).float()
        cells = F.avg_pool2d(pred[:, None], T.CELL)[:, 0] * T.HSCALE
        base = F.avg_pool2d(coarse[:, None], T.CELL)[:, 0] * T.HSCALE
        ok = torch.isfinite(y)
        for name, m in (('land', y >= 0), ('shallow', (y < 0) & (y >= -20)), ('deep', y < -20), ('all', ok)):
            m = m & ok
            acc[name][0] += ((cells - y) ** 2)[m].sum().item(); acc[name][1] += ((base - y) ** 2)[m].sum().item(); acc[name][2] += m.sum().item()
for name, (e, b, n) in acc.items():
    print(f'{name:8s} cells {n:8d}  model {np.sqrt(e / max(n, 1)):6.2f} m   bicubic {np.sqrt(b / max(n, 1)):6.2f} m')
