#!/usr/bin/env python3
"""Trains the height model: from the maps and a coarse height grid to a
height map of 2 m per pixel.

    python3 ml/height_train.py DATA_DIR OUT_DIR [--steps 8000] [--batch 12]

DATA_DIR is ml/height_data.py's output. The model (a U-Net, resnet34) sees
eight channels for every 2 m pixel: the official map (RGB), the Yanis map
(RGB: elevation tints, contour lines, depth shades), a coarse height and
where that coarse height is known. It answers a correction to the coarse
height, in units of 50 m.

The answer is only known every 10 m (GTADB's grid). So training coarsens
that grid to 20, 30 or 40 m, gives the model the coarse grid and asks for
the 10 m grid: the model's 2 m output, averaged over each 5 x 5 pixel cell,
must match the grid (L1 on heights and on their slopes). Learning to add
the detail the maps show beyond a coarse grid, it is then given the full
10 m grid and adds what the maps show below 10 m.

Validation holds out every seventh 640 m block of the map and reports the
error at 10 m against simply interpolating the coarse grid (bicubic): the
model is only worth using if it beats that. Writes OUT_DIR/best.pt,
last.pt and log.json.
"""
import argparse, json, math, os, time
import cv2, numpy as np, torch, torch.nn.functional as F


CELL, WIN = 5, 320                 # 2 m pixels per 10 m cell; window in pixels (640 m)
CW = WIN // CELL                   # cells per window
HSCALE = 50.0


def block_of(r, c): return (r // CW) * 1000 + (c // CW)
def is_val(r, c): return (block_of(r, c) * 2654435761) % 7 == 0


def coarse_of(h, f):
    """Mean of f x f cells (ignoring NaN), back to one value per cell by bicubic
    interpolation: what a grid f times coarser shows."""
    H, W = h.shape
    Hp, Wp = math.ceil(H / f) * f, math.ceil(W / f) * f
    p = np.full((Hp, Wp), np.nan, np.float32); p[:H, :W] = h
    blocks = p.reshape(Hp // f, f, Wp // f, f)
    with np.errstate(invalid='ignore'):
        m = np.nanmean(blocks, axis=(1, 3))
    known = np.isfinite(m)
    filled = np.where(known, m, 0).astype(np.float32)
    up = cv2.resize(filled, (Wp, Hp), interpolation=cv2.INTER_CUBIC)[:H, :W]
    ok = cv2.resize(known.astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_NEAREST)[:H, :W]
    return up, ok


def to_pixels(cells):
    """One value per 10 m cell -> 2 m pixels, smoothly (bicubic on cell centres)."""
    H, W = cells.shape
    return cv2.resize(cells, (W * CELL, H * CELL), interpolation=cv2.INTER_CUBIC)


class Data(torch.utils.data.Dataset):
    def __init__(self, d, val, n, seed=0):
        self.day = cv2.imread(f'{d}/day.png'); self.yanis = cv2.imread(f'{d}/yanis.png')
        self.h = np.load(f'{d}/height.npy')
        H, W = self.h.shape
        self.coarse = {f: coarse_of(self.h, f) for f in (2, 3, 4)}
        rng = np.random.default_rng(seed)
        valid = np.isfinite(self.h)
        self.spots = []
        while len(self.spots) < n:
            r, c = int(rng.integers(0, H - CW)), int(rng.integers(0, W - CW))
            if is_val(r + CW // 2, c + CW // 2) != val: continue
            if valid[r:r + CW, c:c + CW].mean() < 0.6: continue
            self.spots.append((r, c, int(rng.integers(2, 5)) if not val else 4))
        self.val = val

    def __len__(self): return len(self.spots)

    def __getitem__(self, k):
        r, c, f = self.spots[k]
        if not self.val:
            f = int(np.random.randint(2, 5))
        cu, ok = self.coarse[f]
        sl = (slice(r, r + CW), slice(c, c + CW))
        coarse = to_pixels(np.ascontiguousarray(cu[sl])); known = to_pixels(np.ascontiguousarray(ok[sl]))
        P = (slice(r * CELL, (r + CW) * CELL), slice(c * CELL, (c + CW) * CELL))
        img = np.concatenate([self.day[P], self.yanis[P]], 2).astype(np.float32) / 255.0 - 0.5
        x = np.concatenate([img.transpose(2, 0, 1), (coarse / HSCALE)[None], (known > 0.5)[None].astype(np.float32)], 0)
        y = self.h[sl].copy()
        if not self.val and np.random.rand() < 0.5:                       # flips keep slopes meaningful only with the maps flipped too
            x = x[:, :, ::-1]; y = y[:, ::-1]; coarse = coarse[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(coarse / HSCALE)).float(),
                torch.from_numpy(np.ascontiguousarray(y)).float())


def model():
    import segmentation_models_pytorch as smp
    # no batch norm in the decoder, and the encoder's kept at its ImageNet
    # statistics (see train_mode): heights from -300 m to +400 m make batch
    # statistics swing, which shifted whole windows by metres in evaluation
    net = smp.Unet('resnet34', encoder_weights='imagenet', in_channels=8, classes=1, decoder_use_batchnorm=False)
    torch.nn.init.zeros_(net.segmentation_head[0].weight); torch.nn.init.zeros_(net.segmentation_head[0].bias)   # starts as the coarse grid
    return net


def train_mode(net):
    net.train()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d): m.eval()


def predict(net, x, coarse):
    return coarse + net(x)[:, 0]                                         # in units of HSCALE, per 2 m pixel


def losses(pred, y):
    """pred: per 2 m pixel (units of HSCALE); y: per 10 m cell (metres, NaN unknown)."""
    cells = F.avg_pool2d(pred[:, None], CELL)[:, 0] * HSCALE
    ok = torch.isfinite(y); yt = torch.nan_to_num(y)
    l1 = (cells - yt).abs()[ok].mean()
    gx = (cells[:, :, 1:] - cells[:, :, :-1]) - (yt[:, :, 1:] - yt[:, :, :-1]); okx = ok[:, :, 1:] & ok[:, :, :-1]
    gy = (cells[:, 1:] - cells[:, :-1]) - (yt[:, 1:] - yt[:, :-1]); oky = ok[:, 1:] & ok[:, :-1]
    grad = gx.abs()[okx].mean() + gy.abs()[oky].mean()
    tv = (pred[:, :, 1:] - pred[:, :, :-1]).abs().mean() + (pred[:, 1:] - pred[:, :-1]).abs().mean()
    return l1, grad, tv, cells


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=8000); ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    tr = Data(a.data, False, a.steps * a.batch // 4, seed=1)
    va = Data(a.data, True, 240, seed=2)
    print(f'train spots {len(tr)}, val spots {len(va)}', flush=True)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(va, batch_size=a.batch, num_workers=4)
    net = model().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler()
    step, best, log, t0 = 0, 1e9, [], time.time()
    train_mode(net)

    def validate():
        net.eval(); err = base = n = 0.0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x, coarse, y in vl:
                x, coarse, y = x.cuda(), coarse.cuda(), y.cuda()
                _, _, _, cells = losses(predict(net, x, coarse).float(), y)
                ok = torch.isfinite(y)
                bc = F.avg_pool2d(coarse[:, None], CELL)[:, 0] * HSCALE
                err += ((cells - y) ** 2)[ok].sum().item(); base += ((bc - y) ** 2)[ok].sum().item(); n += ok.sum().item()
        train_mode(net)
        return math.sqrt(err / n), math.sqrt(base / n)

    while step < a.steps:
        for x, coarse, y in dl:
            x, coarse, y = x.cuda(non_blocking=True), coarse.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                pred = predict(net, x, coarse)
            l1, grad, tv, _ = losses(pred.float(), y)
            loss = l1 + 2 * grad + 0.02 * HSCALE * tv
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step % 500 == 0 or step == a.steps:
                rmse, base = validate()
                log.append({'step': step, 'loss': float(loss), 'l1_m': float(l1), 'val_rmse_m': rmse, 'bicubic_rmse_m': base, 'min': (time.time() - t0) / 60})
                print(json.dumps(log[-1]), flush=True)
                torch.save(net.state_dict(), f'{a.out}/last.pt')
                if rmse < best: best = rmse; torch.save(net.state_dict(), f'{a.out}/best.pt')
                json.dump(log, open(f'{a.out}/log.json', 'w'), indent=1)
            if step >= a.steps: break
    print('best val rmse', best)
