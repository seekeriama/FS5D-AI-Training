"""Check an exported model on the CPU only (like an office PC without GPU): same answers as PyTorch, speed per image.

Usage: python check_onnx.py <models/date_time folder>
"""
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train  # noqa: E402

d = sys.argv[1]
meta = json.load(open(os.path.join(d, "model.json"), encoding="utf-8"))
rows, X, S, y, classes, *_ = train.load_dataset(os.path.join(train.ROOT, "data"), 1)
idx = np.random.default_rng(0).choice(len(y), 1000, replace=False)
Xf, Sf = X[idx].astype(np.float32), S[idx]

sess = ort.InferenceSession(os.path.join(d, "defect_model.onnx"), providers=["CPUExecutionProvider"])
t = time.time()
p_onnx = np.concatenate([sess.run(None, {"image": Xf[i:i + 1], "size": Sf[i:i + 1]})[0] for i in range(len(idx))])
dt1 = (time.time() - t) / len(idx) * 1000
t = time.time()
p_b = np.concatenate([sess.run(None, {"image": Xf[i:i + 64], "size": Sf[i:i + 64]})[0] for i in range(0, len(idx), 64)])
dtb = (time.time() - t) / len(idx) * 1000

net = train.Net(len(meta["classes"]))
net.load_state_dict(torch.load(os.path.join(d, "weights.pt")))
net.eval()
with torch.no_grad():
    p_t = torch.softmax(net(torch.from_numpy(Xf), torch.from_numpy(Sf)), 1).numpy()
print(f"ONNX vs PyTorch max diff: {np.abs(p_onnx - p_t).max():.2e}; batch vs single: {np.abs(p_onnx - p_b).max():.2e}")
print(f"CPU time per image: {dt1:.1f} ms one by one, {dtb:.1f} ms in batches of 64 "
      f"-> 10,000 defects in {dtb * 10:.0f} s")
print(f"model file: {os.path.getsize(os.path.join(d, 'defect_model.onnx')) / 1e6:.1f} MB")
