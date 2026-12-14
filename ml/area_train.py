#!/usr/bin/env python3
"""Trains the surface and building model: a U-Net that gives every pixel of a
GTA map picture its surface class (make_tiles.CLASSES) and marks the edges
between buildings, so buildings that touch come out as separate polygons.

    python3 area_train.py DATA_DIR OUT_DIR [--steps 20000] [--batch 12] [--init CKPT]
                          [--gta GTA_DIR --gta-share 0.2]

DATA_DIR holds region_{i}_sat.png, region_{i}_cls.png and region_{i}_bld.png
(ml/make_regions.py --areas). Regions with i % 10 == 9 are kept for
validation. Training crops 512 px patches at random, turned and mirrored.

GTA_DIR holds regions cut from the GTA map itself (ml/gta_regions.py), whose
labels are known only in part: class 255 marks a pixel without a label, and
a region without a _bld.png has no building edges to learn. --gta-share of
the training patches come from there.

Output: 10 channels, 9 class logits and 1 building-edge logit. The edge
target is every building pixel next to a pixel of another building or of no
building, 2 px wide. Loss: cross-entropy for the classes plus weighted binary
cross-entropy for the edges. Every 2000 steps the per-class IoU on the
validation regions is printed and the weights are saved (last.pt, best.pt by
mean IoU).

Needs torch, segmentation_models_pytorch, opencv.
"""
import argparse, glob, os, re, time
import cv2, numpy as np, torch, torch.nn.functional as F
import segmentation_models_pytorch as smp

NC = 9
PATCH = 512


def edges(bld):
    """Building pixels that touch another building or no building, about 2 px wide."""
    b = bld.astype(np.int32)
    e = np.zeros(b.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        d = b != np.roll(b, (-dy, -dx), (0, 1))
        e |= d | np.roll(d, (dy, dx), (0, 1))
    return e & (b > 0)


def edge_target(f):
    """1 on building edges, 0 elsewhere, 255 where nothing is known (no _bld.png)."""
    b = f.replace('_sat.png', '_bld.png')
    if not os.path.exists(b):
        return np.full(cv2.imread(f.replace('_sat.png', '_cls.png'), cv2.IMREAD_GRAYSCALE).shape, 255, np.uint8)
    return edges(cv2.imread(b, cv2.IMREAD_UNCHANGED)).astype(np.uint8)


def mapped(f):
    """The region as memory-mapped arrays (written once next to the PNGs), so the
    data loader workers share the pages instead of each holding a copy."""
    out = []
    for suffix, load in (('_sat', lambda: cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)),
                         ('_cls', lambda: cv2.imread(f.replace('_sat.png', '_cls.png'), cv2.IMREAD_GRAYSCALE)),
                         ('_edg', lambda: edge_target(f))):
        npy = f.replace('_sat.png', suffix + '.npy')
        if not os.path.exists(npy): np.save(npy, load())
        out.append(np.load(npy, mmap_mode='r'))
    return out


class Regions(torch.utils.data.Dataset):
    def __init__(self, files, train, n=None, extra=(), extra_share=0.0):
        self.files, self.train = files, train
        self.n = n or len(files)
        self.arr = [mapped(f) for f in files]
        self.extra = [mapped(f) for f in extra]
        self.share = extra_share if self.extra else 0.0

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if self.train:
            pool = self.extra if np.random.rand() < self.share else self.arr
            img, cls, edg = pool[np.random.randint(len(pool))]
            y, x = np.random.randint(0, img.shape[0] - PATCH + 1, 2)
            img, cls, edg = img[y:y + PATCH, x:x + PATCH], cls[y:y + PATCH, x:x + PATCH], edg[y:y + PATCH, x:x + PATCH]
            r = np.random.randint(4)
            img, cls, edg = np.rot90(img, r), np.rot90(cls, r), np.rot90(edg, r)
            if np.random.rand() < 0.5: img, cls, edg = img[:, ::-1], cls[:, ::-1], edg[:, ::-1]
        else:
            i, q = divmod(k, 16)
            img, cls, edg = self.arr[i]
            y, x = (q // 4) * PATCH, (q % 4) * PATCH
            img, cls, edg = img[y:y + PATCH, x:x + PATCH], cls[y:y + PATCH, x:x + PATCH], edg[y:y + PATCH, x:x + PATCH]
        img = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255
        return img, torch.from_numpy(np.ascontiguousarray(cls)).long(), torch.from_numpy(np.ascontiguousarray(edg)).float()


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def model():
    return smp.Unet('resnet34', encoder_weights='imagenet', in_channels=3, classes=NC + 1)


def evaluate(net, loader, dev):
    net.eval(); inter = np.zeros(NC); union = np.zeros(NC); ei = eu = 0
    with torch.no_grad():
        for img, cls, edg in loader:
            img = ((img - MEAN) / STD).to(dev); cls = cls.to(dev); edg = edg.to(dev)
            out = net(img); p = out[:, :NC].argmax(1); e = out[:, NC] > 0
            known = cls != 255; eknown = edg != 255
            for c in range(NC):
                inter[c] += ((p == c) & (cls == c)).sum().item(); union[c] += (((p == c) & known) | (cls == c)).sum().item()
            ei += (e & (edg == 1)).sum().item(); eu += ((e & eknown) | (edg == 1)).sum().item()
    net.train()
    iou = inter / np.maximum(union, 1)
    return iou, ei / max(eu, 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--init')
    ap.add_argument('--gta'); ap.add_argument('--gta-share', type=float, default=0.2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(f'{a.data}/region_*_sat.png'), key=lambda f: int(re.findall(r'region_(\d+)_', f)[0]))
    files = [f for f in files if os.path.exists(f.replace('_sat.png', '_cls.png'))]
    num = lambda f: int(re.findall(r'region_(\d+)_', f)[0])
    tr = [f for f in files if num(f) % 10 != 9]; va = [f for f in files if num(f) % 10 == 9][:40]
    gta = sorted(glob.glob(f'{a.gta}/region_*_sat.png')) if a.gta else []
    print(len(tr), 'training regions,', len(va), 'validation regions,', len(gta), 'GTA regions', flush=True)
    dev = 'cuda'
    net = model().to(dev)
    if a.init: net.load_state_dict(torch.load(a.init, map_location='cpu'))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    dl = torch.utils.data.DataLoader(Regions(tr, True, n=a.steps * a.batch, extra=gta, extra_share=a.gta_share),
                                     batch_size=a.batch, num_workers=3, persistent_workers=True)
    vl = torch.utils.data.DataLoader(Regions(va, False, n=len(va) * 16), batch_size=8, num_workers=2)
    scaler = torch.amp.GradScaler()
    mean, std = MEAN.to(dev), STD.to(dev)
    best, t0 = -1, time.time()
    for step, (img, cls, edg) in enumerate(dl, 1):
        img = ((img.to(dev) - mean) / std); cls = cls.to(dev); edg = edg.to(dev)
        with torch.autocast('cuda', dtype=torch.float16):
            out = net(img)
            known = (edg != 255).float()
            eloss = F.binary_cross_entropy_with_logits(out[:, NC], edg.clamp(max=1), pos_weight=torch.tensor(5.0, device=dev), reduction='none')
            loss = F.cross_entropy(out[:, :NC], cls, ignore_index=255) + (eloss * known).sum() / known.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if step % 100 == 0:
            print(f'step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s', flush=True)
        if step % 2000 == 0 or step == a.steps:
            iou, eiou = evaluate(net, vl, dev)
            m = float(np.mean(iou))
            print(f'step {step} IoU ' + ' '.join(f'{n}={v:.3f}' for n, v in zip(
                ['ground', 'water', 'park', 'natural', 'sand', 'paved', 'building', 'road', 'rail'], iou)) + f' mean={m:.3f} edges={eiou:.3f}', flush=True)
            torch.save(net.state_dict(), f'{a.out}/last.pt')
            if m > best: best = m; torch.save(net.state_dict(), f'{a.out}/best.pt')
        if step >= a.steps: break
