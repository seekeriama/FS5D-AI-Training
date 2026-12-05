"""Train the FS5D defect image classifier from defect libraries made by the FS5D Viewer Library tab.

Usage: python train.py [--data DIR] [--epochs N] [--target-precision P] [--cpu]

Every folder under --data (default: data/) that holds a library.json is read; the target type of each entry is its
label. Optional data/type_map.csv (columns old_name,new_name) renames or merges types before training; a new_name of
"-" drops that type. Types with fewer than --min-count images are left out (the model will answer "Uncertain" for
them).

Steps:
1. Cross-validation by period: for each period, a model trained on the other periods predicts that period. These
   out-of-fold predictions measure how the model does on a production day it has never seen, and give the
   confidence threshold that reaches --target-precision.
2. A final model is trained on all images and exported to ONNX for the FS5D Viewer.
Output: models/<date_time>/ (defect_model.onnx, model.json, report.md, PNG charts, oof_predictions.csv).
"""
import argparse
import collections
import csv
import datetime
import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
HDR = 0x5F
CROP = 112  # pixels around the image centre, native resolution
CHANNELS = 6
# background grey level of each channel (border median of the library images); used for padding and normalisation
BG = np.array([128, 128, 10, 127, 128, 129], np.float32)
NORM = 64.0


# ---------------------------------------------------------------- data
def read_bin(path):
    """6 planes of a .bin defect image -> uint8 array (6, h, w)."""
    with open(path, "rb") as f:
        d = f.read()
    u = lambda o: struct.unpack_from("<I", d, o)[0]
    bits, pitch, w, h, n = u(0x4B), u(0x4F), u(0x53), u(0x57), u(0x5B)
    if bits != 8 or not (0 < w <= 20000 and 0 < h <= 20000) or pitch < w or HDR + n > len(d) or n // (pitch * h) < CHANNELS:
        raise ValueError(f"unsupported .bin (w={w} h={h} bits={bits} n={n})")
    return np.frombuffer(d, np.uint8, CHANNELS * pitch * h, HDR).reshape(CHANNELS, h, pitch)[:, :, :w]


def center_crop(a, size=CROP):
    """Centre crop / pad (with the background level) to (6, size, size), native resolution."""
    c, h, w = a.shape
    out = np.empty((c, size, size), np.uint8)
    out[:] = BG.astype(np.uint8)[:, None, None]
    sy, sx = max(0, (h - size) // 2), max(0, (w - size) // 2)
    dy, dx = max(0, (size - h) // 2), max(0, (size - w) // 2)
    hh, ww = min(h, size), min(w, size)
    out[:, dy:dy + hh, dx:dx + ww] = a[:, sy:sy + hh, sx:sx + ww]
    return out


def size_features(w, h):
    return [np.log(w) - 4.5, np.log(h) - 4.5]


def load_type_map(data_dir):
    p = os.path.join(data_dir, "type_map.csv")
    m = {}
    if os.path.isfile(p):
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("old_name"):
                    m[r["old_name"].strip()] = (r.get("new_name") or "").strip()
    return m


def load_dataset(data_dir, min_count):
    tmap = load_type_map(data_dir)
    libs = sorted(os.path.join(dp) for dp, _, fs in os.walk(data_dir) if "library.json" in fs)
    if not libs:
        sys.exit(f"no library.json under {data_dir}")
    rows, errors = [], []
    for lib in libs:
        with open(os.path.join(lib, "library.json"), encoding="utf-8") as f:
            entries = json.load(f).get("entries", [])
        for e in entries:
            t = tmap.get(e.get("target", ""), e.get("target", ""))
            if not t or t == "-" or not str(e.get("file", "")).lower().endswith(".bin"):
                continue
            rows.append(dict(lib=os.path.relpath(lib, data_dir), file=e["file"], label=t, scanner=e.get("scanner", ""),
                             period=e.get("period", "?"), uuid=e.get("uuid", "")))
    # same defect in two libraries: keep the first
    seen, uniq = set(), []
    for r in rows:
        k = r["uuid"] or (r["lib"], r["file"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    counts = collections.Counter(r["label"] for r in uniq)
    classes = sorted([t for t, c in counts.items() if c >= min_count], key=lambda t: -counts[t])
    dropped = {t: c for t, c in counts.items() if c < min_count}
    keep = [r for r in uniq if r["label"] in classes]
    X = np.empty((len(keep), CHANNELS, CROP, CROP), np.uint8)
    S = np.empty((len(keep), 2), np.float32)
    ok = []
    t0 = time.time()
    for i, r in enumerate(keep):
        try:
            a = read_bin(os.path.join(data_dir, r["lib"], r["file"]))
        except Exception as ex:  # damaged file: report and skip
            errors.append((r["file"], str(ex)))
            continue
        X[len(ok)] = center_crop(a)
        S[len(ok)] = size_features(a.shape[2], a.shape[1])
        ok.append(r)
    X, S = X[:len(ok)], S[:len(ok)]
    y = np.array([classes.index(r["label"]) for r in ok], np.int64)
    print(f"loaded {len(ok)} images from {len(libs)} libraries in {time.time() - t0:.0f} s; classes {classes}; "
          f"left out (too few) {dropped}; damaged {len(errors)}")
    return ok, X, S, y, classes, dropped, errors, libs, tmap


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, k):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(CHANNELS, 32), block(32, 64), block(64, 96), block(96, 128))
        self.head = nn.Sequential(nn.Linear(128 + 2, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, k))

    def forward(self, image, size):
        x = (image - torch.as_tensor(BG, device=image.device).view(1, -1, 1, 1)) / NORM
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        return self.head(torch.cat([x, size], 1))


class Exported(nn.Module):
    """ONNX graph: image float32 [N,6,112,112] (raw grey 0..255), size float32 [N,2] -> prob [N,K]."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, size):
        return torch.softmax(self.net(image, size), 1)


def augment(xb):
    """Random shift up to 6 px (no flips: the light / dark patterns have a fixed direction) and a small gain."""
    n = xb.shape[0]
    pad = 6
    bg = torch.as_tensor(BG, device=xb.device).view(1, -1, 1, 1)
    big = F.pad(xb - bg, (pad, pad, pad, pad)) + bg
    dx, dy = np.random.randint(0, 2 * pad + 1, 2)
    out = big[:, :, dy:dy + CROP, dx:dx + CROP]
    gain = torch.empty(n, 1, 1, 1, device=xb.device).uniform_(0.9, 1.1)
    return (out - bg) * gain + bg


def train_model(X, S, y, k, epochs, dev, bs=128, log=""):
    torch.manual_seed(0)
    np.random.seed(0)
    net = Net(k).to(dev)
    cnt = np.bincount(y, minlength=k).astype(np.float32)
    w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4, foreach=False)
    steps = epochs * ((len(y) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    Xt, St, yt = torch.from_numpy(X), torch.from_numpy(S), torch.from_numpy(y)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(y))
        tot = 0.0
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            xb = augment(Xt[idx].to(dev).float())
            loss = F.cross_entropy(net(xb, St[idx].to(dev)), yt[idx].to(dev), weight=w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach().cpu()) * len(idx)
        if ep % 5 == 4 or ep == epochs - 1:
            print(f"  {log} epoch {ep + 1}/{epochs} loss {tot / len(y):.3f} ({time.time() - t0:.0f} s)", flush=True)
    return net


@torch.no_grad()
def predict(net, X, S, dev, bs=256):
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(net(torch.from_numpy(X[i:i + bs]).to(dev).float(), torch.from_numpy(S[i:i + bs]).to(dev)), 1).cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- thresholds / report
def class_thresholds(prob, y, target, min_accepted=10):
    """One confidence threshold per predicted type: the lowest one whose accepted predictions of that type still reach
    the target precision (with at least min_accepted of them). A type that never reaches it gets 1.01: the AI then
    always answers Uncertain for it."""
    pred, conf = prob.argmax(1), prob.max(1)
    thr = np.full(prob.shape[1], 1.01)
    for c in range(prob.shape[1]):
        m = np.where(pred == c)[0]
        if len(m) == 0:
            continue
        o = m[np.argsort(-conf[m])]
        n = np.arange(1, len(o) + 1)
        prec = np.cumsum(y[o] == c) / n
        ok = np.where((prec >= target) & (n >= min_accepted))[0]
        if len(ok):
            thr[c] = float(conf[o[ok.max()]])
    return thr


def accepted_mask(prob, thr):
    return prob.max(1) >= np.asarray(thr)[prob.argmax(1)]


def confusion(y, p, k):
    m = np.zeros((k, k), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def md_table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def plots(out, classes, y, prob, thr, rows, data_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(classes)
    pred, conf = prob.argmax(1), prob.max(1)
    correct = (pred == y).astype(float)
    acc = accepted_mask(prob, thr)
    # precision / coverage curve of a single threshold, and the point of the per-type thresholds
    order = np.argsort(-conf)
    n = np.arange(1, len(y) + 1)
    prec = np.cumsum(correct[order]) / n
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(n / len(y) * 100, prec * 100, label="one threshold for all types")
    if acc.any():
        ax.plot([acc.mean() * 100], [correct[acc].mean() * 100], "ro", label="per-type thresholds (used)")
    ax.set_xlabel("Coverage: defects classified by the AI (%)")
    ax.set_ylabel("Precision of those (%)")
    ax.set_ylim(max(50, prec.min() * 100 - 2), 100.5)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "precision_coverage.png"), dpi=90)
    plt.close(fig)
    # confusion matrices: all, and accepted only
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, sel, title in ((axs[0], np.ones(len(y), bool), "All defects (no threshold)"), (axs[1], acc, "Accepted by the AI (per-type thresholds)")):
        m = confusion(y[sel], pred[sel], k)
        ax.imshow(m, cmap="Blues")
        for i in range(k):
            for j in range(k):
                ax.text(j, i, m[i, j], ha="center", va="center", color="w" if m[i, j] > max(m.max(), 1) / 2 else "k", fontsize=9)
        ax.set_xticks(range(k), classes, rotation=45)
        ax.set_yticks(range(k), classes)
        ax.set_xlabel("AI")
        ax.set_ylabel("Your label")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "confusion.png"), dpi=90)
    plt.close(fig)
    # most confident disagreements: the label may be wrong, or the AI is wrong
    dis = [i for i in np.argsort(-conf) if pred[i] != y[i]][:40]
    if dis:
        cols = 8
        rws = (len(dis) + cols - 1) // cols
        fig, axs = plt.subplots(rws * 2, cols, figsize=(cols * 1.6, rws * 3.4))
        axs = np.atleast_2d(axs)
        for a in axs.ravel():
            a.axis("off")
        for n_, i in enumerate(dis):
            r, c = divmod(n_, cols)
            a = read_bin(os.path.join(data_dir, rows[i]["lib"], rows[i]["file"]))
            for q, ch in enumerate((0, 4)):
                axs[2 * r + q, c].imshow(a[ch], cmap="gray", vmin=0, vmax=255)
            axs[2 * r, c].set_title(f"#{n_ + 1} {classes[y[i]]}\nAI: {classes[pred[i]]} {conf[i]:.2f}", fontsize=7)
        fig.suptitle("Most confident disagreements (top: channel 0, bottom: channel 4). Title: your label / AI", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "disagreements.png"), dpi=80)
        plt.close(fig)
    return dis


def write_report(out, rows, y, prob, classes, target, data_dir, header):
    """Per-type thresholds from the out-of-fold predictions, report.md, charts and oof_predictions.csv.
    Returns (thresholds, precision, coverage)."""
    # a period with a single type says nothing about telling types apart and makes its type look too easy:
    # the thresholds come from the periods with at least 2 types (all periods if there are none)
    labels_of = collections.defaultdict(set)
    for r, t in zip(rows, y):
        labels_of[r["period"]].add(int(t))
    mixed = np.array([len(labels_of[r["period"]]) >= 2 for r in rows])
    if not mixed.any():
        mixed[:] = True
    thr = class_thresholds(prob[mixed], y[mixed], target)
    pred, conf = prob.argmax(1), prob.max(1)
    correct = pred == y
    acc = accepted_mask(prob, thr)
    prec = float(correct[acc].mean()) if acc.any() else float("nan")
    cov = float(acc.mean())
    periods = sorted({r["period"] for r in rows})
    per = np.array([r["period"] for r in rows])
    rep = list(header)
    rep.append("\n## Cross-validation by period\n\nEach period is predicted by a model that never saw it.\n\n")
    fold_rows = []
    for p in periods:
        s = per == p
        fold_rows.append([p, int(s.sum()), f"{correct[s].mean() * 100:.1f}%", f"{acc[s].mean() * 100:.1f}%",
                          f"{correct[s & acc].mean() * 100:.1f}%" if (s & acc).any() else "-"])
    rep.append(md_table(["Test period", "Images", "Accuracy (all)", "Coverage", "Precision (accepted)"], fold_rows))
    rep.append(f"\nAccuracy on all defects (no threshold): **{correct.mean() * 100:.1f}%**\n\n")
    rep.append(f"With the per-type thresholds for precision >= {target * 100:.0f}%: precision **{prec * 100:.1f}%**, "
               f"coverage **{cov * 100:.1f}%** (the rest is Uncertain).\n\n")
    single = sorted({r["period"] for r, m in zip(rows, mixed) if not m})
    if single:
        pm = float(correct[acc & mixed].mean()) if (acc & mixed).any() else float("nan")
        rep.append(f"Periods with a single type ({', '.join(single)}) are left out when the thresholds are chosen. "
                   f"On the periods with several types only: precision **{pm * 100:.1f}%**, coverage "
                   f"**{(acc & mixed).sum() / max(mixed.sum(), 1) * 100:.1f}%**.\n\n")
    prow = []
    for i, c in enumerate(classes):
        s = y == i
        pa = (pred == i) & acc
        prow.append([c, int(s.sum()), f"{(pred[s] == i).mean() * 100:.1f}%",
                     "never (always Uncertain)" if thr[i] > 1 else f"{thr[i]:.3f}",
                     f"{(s & acc & correct).sum() / max(s.sum(), 1) * 100:.1f}%",
                     f"{(y[pa] == i).mean() * 100:.1f}% ({int(pa.sum())})" if pa.any() else "-"])
    rep.append(md_table(["Type", "Images", "Recall (all)", "Threshold", "Auto-classified correctly",
                         "Precision when the AI says this type (n)"], prow))
    rep.append("\n![precision / coverage](precision_coverage.png)\n\n![confusion](confusion.png)\n")
    dis = plots(out, classes, y, prob, thr, rows, data_dir)
    rep.append(f"\n## Disagreements\n\n{int((~correct).sum())} defects where the AI disagrees with the label; the "
               f"{len(dis)} most confident are in disagreements.png and all are in oof_predictions.csv "
               "(disagreements first, most confident first). Check them in the Library: some may be labelled wrongly.\n\n"
               "![disagreements](disagreements.png)\n")
    with open(os.path.join(out, "oof_predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["library", "file", "period", "scanner_type", "your_label", "ai_type", "confidence", "agrees", "accepted"] + [f"p_{c}" for c in classes])
        for i in np.lexsort((-conf, correct)):
            r = rows[i]
            w.writerow([r["lib"], r["file"], r["period"], r["scanner"], classes[y[i]], classes[pred[i]], f"{conf[i]:.4f}",
                        int(correct[i]), int(acc[i])] + [f"{v:.4f}" for v in prob[i]])
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("".join(rep))
    return thr, prec, cov


def read_oof(out):
    """rows, y, prob, classes back from oof_predictions.csv (for rethreshold.py)."""
    with open(os.path.join(out, "oof_predictions.csv"), encoding="utf-8-sig", newline="") as f:
        rd = list(csv.DictReader(f))
    classes = [k[2:] for k in rd[0] if k.startswith("p_")]
    rows = [dict(lib=r["library"], file=r["file"], period=r["period"], scanner=r["scanner_type"]) for r in rd]
    y = np.array([classes.index(r["your_label"]) for r in rd])
    prob = np.array([[float(r["p_" + c]) for c in classes] for r in rd], np.float32)
    return rows, y, prob, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--target-precision", type=float, default=0.98)
    ap.add_argument("--min-count", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128,
                    help="images per training step; lower it (e.g. 32) when the GPU runs out of memory")
    ap.add_argument("--folds", type=int, default=0,
                    help="cross-validation folds; the periods are grouped into this many folds of about the same size "
                         "(0 = one fold per period). Fewer folds train faster")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.batch_size < 1:
        ap.error("--batch-size must be at least 1")
    if a.folds < 0 or a.folds == 1:
        ap.error("--folds must be 0 or at least 2")
    if a.cpu:
        dev = torch.device("cpu")
    elif torch.cuda.is_available():
        # NVIDIA (CUDA build of PyTorch) or AMD (ROCm build: same torch.cuda API, torch.version.hip is set)
        dev = torch.device("cuda")
        print(f"GPU ({'ROCm' if torch.version.hip else 'CUDA'}):", torch.cuda.get_device_name(0))
    else:
        try:
            import torch_directml
            dev = torch_directml.device()
            print("GPU (DirectML):", torch_directml.device_name(0))
        except Exception:
            try:
                import torchvulkan  # noqa: F401  (registers the "vulkan" device)
                dev = torch.device("vulkan")
                print("GPU (Vulkan):", torch.vulkan.get_device_name(0))
            except Exception:
                dev = torch.device("cpu")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(ROOT, "models", stamp)
    os.makedirs(out, exist_ok=True)
    rows, X, S, y, classes, dropped, errors, libs, tmap = load_dataset(a.data, a.min_count)
    k = len(classes)
    periods = sorted({r["period"] for r in rows})
    if len(periods) < 2:
        sys.exit("need defects from at least 2 periods for the cross-validation")
    per = np.array([periods.index(r["period"]) for r in rows])

    # 1. cross-validation by period: whole periods are held out, largest periods spread first over the folds
    nf = len(periods) if a.folds == 0 else min(a.folds, len(periods))
    groups = [[] for _ in range(nf)]
    size = np.bincount(per, minlength=len(periods))
    for i in sorted(range(len(periods)), key=lambda i: (-size[i], periods[i])):
        min(groups, key=lambda g: sum(size[j] for j in g)).append(i)
    prob = np.zeros((len(y), k), np.float32)
    for f, g in enumerate(groups):
        te = np.isin(per, g)
        print(f"fold {f + 1}/{nf}: test period {', '.join(periods[i] for i in sorted(g))} ({te.sum()} images)", flush=True)
        net = train_model(X[~te], S[~te], y[~te], k, a.epochs, dev, a.batch_size, log=f"fold {f + 1}")
        prob[te] = predict(net, X[te], S[te], dev, a.batch_size)

    # 2. final model on everything
    print("final model on all images", flush=True)
    net = train_model(X, S, y, k, a.epochs, dev, a.batch_size, log="final")
    net = net.to("cpu").eval()
    torch.onnx.export(Exported(net), (torch.zeros(1, CHANNELS, CROP, CROP), torch.zeros(1, 2)), os.path.join(out, "defect_model.onnx"),
                      input_names=["image", "size"], output_names=["prob"],
                      dynamic_axes={"image": {0: "n"}, "size": {0: "n"}, "prob": {0: "n"}}, opset_version=13)
    torch.save(net.state_dict(), os.path.join(out, "weights.pt"))

    counts = collections.Counter(classes[i] for i in y)
    header = [f"# FS5D defect AI model {stamp}\n\n",
              f"Libraries: {', '.join(os.path.relpath(l, a.data) for l in libs)}; periods: {len(periods)}; images: {len(y)}.\n\n",
              md_table(["Type", "Images"], [[c, counts[c]] for c in classes])]
    if dropped:
        header.append(f"\nLeft out (fewer than {a.min_count} images): {dropped}\n")
    if errors:
        header.append(f"\nDamaged files skipped: {len(errors)}\n")
    thr, prec, cov = write_report(out, rows, y, prob, classes, a.target_precision, a.data, header)
    meta = dict(
        created=stamp, classes=classes, thresholds={c: round(float(t), 4) for c, t in zip(classes, thr)},
        threshold_note="a prediction is accepted when its probability >= the threshold of the predicted type; > 1 = never",
        target_precision=a.target_precision, cv_precision=prec, cv_coverage=cov,
        input=dict(crop=CROP, channels=CHANNELS, background=BG.tolist(),
                   image="float32 [N,6,crop,crop]: raw grey levels 0..255 of the 6 planes, centre crop / pad with the background",
                   size="float32 [N,2]: ln(width px) - 4.5, ln(height px) - 4.5 of the whole defect image"),
        output="prob float32 [N, classes] (softmax)",
        images_per_class=dict(counts), left_out_types=dropped, periods=periods,
        libraries=[os.path.relpath(l, a.data) for l in libs], type_map=tmap, epochs=a.epochs, folds=nf,
        batch_size=a.batch_size)
    with open(os.path.join(out, "model.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"done: {out}\nprecision {prec * 100:.1f}%, coverage {cov * 100:.1f}%")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        if "memory" not in str(e).lower():
            raise
        sys.exit(f"\n{e}\n\n"
                 "Card đồ hoạ không đủ bộ nhớ: chạy lại với --batch-size nhỏ hơn (ví dụ train.bat --batch-size 32),\n"
                 "hoặc huấn luyện bằng CPU: train.bat --cpu\n"
                 "The graphics card ran out of memory: run again with a smaller --batch-size\n"
                 "(e.g. train.bat --batch-size 32), or train on the CPU: train.bat --cpu")
