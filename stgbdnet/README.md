# STGBD-Net multiframe integration

Imported from the author's [STD2Net repository](https://github.com/greekinRoma/STD2Net/tree/02ce26ec8d5b571cb0c0ae3660cd0d848e970696/models/STDecNet), commit `02ce26ec8d5b571cb0c0ae3660cd0d848e970696`.

`STGBDNet` and `TGDM` are the canonical class names, following the paper. The historical names `STDecNet` and `TDecM` remain compatibility aliases. This is an integration of the archived implementation, not a new implementation derived solely from the paper. The source contains extra temporal basis terms and local/current-frame branches relative to equations (27)–(32). Those branches and all parameter names are retained for checkpoint compatibility.

## Model API

```python
import torch
from stgbdnet import STGBDNet

model = STGBDNet().cuda().eval()
# Oldest to newest; the fifth frame is the target frame.
clip = torch.randn(1, 1, 5, 256, 256, device='cuda')
with torch.inference_mode():
    logits = model(clip)                 # [B, 1, 1, H, W]
    probability = logits.sigmoid()
```

The native API returns **logits**, exactly as the source does. It accepts `[B,1,5,H,W]`; H and W must be multiples of 16 and at least 32. CPU and CUDA are supported. The CLI pads and crops arbitrary nonempty image sizes automatically.

The existing project wrapper also accepts `Net('STGBDNet')`, `Net('STGBD-Net')`, or `Net('STDecNet')`. It takes the same five-dimensional input and returns **probabilities** `[B,1,H,W]`, compatible with the project's SoftIoU loss and a last-frame target `[B,1,H,W]`. The standalone package avoids imports of unrelated comparison models.

The single-frame `train.py` and `reproduce.py` do not construct temporal clips and must not be used to train or evaluate this model. Its spatial feature extractor has a different output head from the released single-frame model; the two `best.pth.tar` files are not STGBD-Net checkpoints.

## Inference with a checkpoint

Prepare a NumPy array `[5,H,W]`, with consecutive grayscale frames in chronological order. Use raw intensities for the dataset-specific normalization modes:

```bash
python -B -m stgbdnet \
  --input clip.npy \
  --checkpoint /path/to/STGBDNet_state_dict.pth \
  --normalization nudt-mirsdt \
  --output prediction.npy \
  --device cuda
```

Normalization follows the source data loaders: `nudt-mirsdt` uses `(x-105.4025)/26.6452`; `irdst` uses `x/255`. Use `none` only for already-normalized input. Output is the target frame's probability map `[H,W]`; a binary mask can be obtained with `prediction > 0.5`.

The loader accepts a native state dictionary, a dictionary with a `state_dict` member, or DataParallel keys prefixed by `module.`. It uses `weights_only=True` and strict loading. It does not load pickled model objects. Existing output files are not overwritten.

## Training integration

Feed actual consecutive clips and supervise the final frame. A minimal update using the native logits API is:

```python
model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# clips: [B,1,5,H,W]; target: binary final-frame masks [B,1,H,W]
optimizer.zero_grad()
probability = model(clips).squeeze(2).sigmoid()
intersection = (probability * target).sum()
loss = 1 - (intersection + 1) / (
    probability.sum() + target.sum() - intersection + 1
)
loss.backward()
optimizer.step()
```

The paper uses 20 epochs and batch size 4 for multiframe training. A full dataset training/evaluation runner and benchmark scores are not included in this integration. No multiframe pretrained weights were present in the source repository; no paper-result reproduction is claimed.

## Changes and validation

Only the model's required source modules were imported. Unused attention imports were removed. Fixed gradient kernels are now nonpersistent buffers, enabling device transfers without adding checkpoint keys. A temporal reshape was corrected from `[B,C,W,H]` to `[B,C,H,W]`; invalid frame counts and incompatible spatial sizes now fail explicitly. Existing single-frame model files and weights were not changed.

Validation on December 29, 2026:

- Strict loading of the original model's complete state dictionary into the merged model.
- Exact CUDA output equality with the original implementation on a square five-frame input (maximum absolute difference `0.0`, shared randomly initialized weights).
- CPU and CUDA forward/backward/Adam updates on rectangular clips with finite outputs/gradients.
- CPU checkpoint round trip and invalid-input tests.

These are functional tests, not accuracy measurements. Run the portable tests with:

```bash
python -B -m unittest discover -s tests -p test_stgbdnet.py
```
