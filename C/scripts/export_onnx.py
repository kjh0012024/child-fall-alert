"""Export a trained classifier to ONNX and check it gives the same output as PyTorch (hand-off to Member E).

  python scripts/export_onnx.py runs_a09/x/best.pt DATA --out onnx/x.onnx

Input  x: (1,3,64,17,1) float32 = skel.to_input(window) -- the normalisation is NOT inside the ONNX file.
Output logits: (1, n_classes), apply softmax; class order = model.classes (printed below).
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from skel import to_input
from train_cls import load

p = argparse.ArgumentParser(); p.add_argument("weights"); p.add_argument("data"); p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=64, help="real clips compared")
a = p.parse_args()
import onnxruntime as ort

model = load(a.weights)
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
# the new exporter fails on LSTC-MDA (torch 2.15, constant folding), the TorchScript one converts it correctly
kw = dict(dynamo=False, opset_version=17) if type(model).__name__ == "LSTC" else dict(dynamo=True, opset_version=18, external_data=False)
torch.onnx.export(model, (torch.zeros(1, 3, model.T, 17, 1),), str(out), input_names=["x"], output_names=["logits"], verbose=False, **kw)
sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
files = sorted((Path(a.data) / "poses").glob("*.npz"))
files = files[::max(len(files) // a.n, 1)][:a.n]
diff, agree = 0.0, 0
for f in files:
    x = to_input(np.load(f)["keypoints"], model.T, model.center)[None]
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = sess.run(None, {"x": x})[0]
    diff, agree = max(diff, float(np.abs(ref - got).max())), agree + int(ref.argmax() == got.argmax())
print(f"{out}  {out.stat().st_size / 1e6:.2f} MB | classes {model.classes} | window {model.win_sec}s, center={model.center}")
print(f"PyTorch vs ONNX Runtime on {len(files)} clips: max logit difference {diff:.2e}, same class {agree}/{len(files)}")
assert diff < 1e-3 and agree == len(files), "ONNX output differs from PyTorch"
