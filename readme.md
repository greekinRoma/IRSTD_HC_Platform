<p align="center">
  <img src="figs/stgbd-net.svg" width="100%" alt="STGBD-Net — a small infrared target moving across five frames">
</p>

<h3 align="center">
  Spatio-Temporal Gradient Basis Decomposition Network<br>
  for Infrared Small Target Detection
</h3>

<p align="center">
  Chen&nbsp;Hu · Mingyu&nbsp;Zhou · Shuai&nbsp;Yuan · Hongbo&nbsp;Hu · Zhenming&nbsp;Peng · Tian&nbsp;Pu · Xiying&nbsp;Li<br>
  <em>IEEE Transactions on Geoscience and Remote Sensing</em> · Vol. 64 · 2026
</p>

<p align="center">
  <strong>
    <a href="https://doi.org/10.1109/TGRS.2026.3701189">Paper</a> &ensp;
    <a href="#results">Weights</a> &ensp;
    <a href="#quick-start">Quick&nbsp;start</a> &ensp;
    <a href="#multiframe">Multiframe</a> &ensp;
    <a href="#architecture">Architecture</a> &ensp;
    <a href="#citation">Citation</a> &ensp;
    <a href="REPRODUCE.md">中文复现说明</a>
  </strong>
</p>

**[SGBD-Net](model/SGBDNet/segmentation.py)** uses spatial gradients to find targets just a few pixels wide in an infrared image. **[STGBD-Net](stgbdnet/STGBDNet.py)** compares five consecutive frames to predict the target mask for the last frame.

## Results

The December 29, 2026 evaluation covered both **SGBD-Net** checkpoints and all 865 test images.

| Dataset | Measured mIoU | Paper mIoU | Test images | Weights | Report |
| :--- | ---: | ---: | ---: | :--- | :--- |
| NUDT-SIRST | **95.1229%** | 95.13% | 664 | [Epoch 207](best_ckpt/NUDT-SIRST/best.pth.tar) | [JSON](NUDT-SIRST_reproduction.json) |
| IRSTD-1K | **72.1084%** | 69.40% | 201 | [Epoch 206](best_ckpt/IRSTD-1K/best.pth.tar) | [JSON](IRSTD-1K_reproduction.json) |

The [quick start](#quick-start) reproduces the **measured** scores with the included weights. These differ from the [published results](https://doi.org/10.1109/TGRS.2026.3701189), particularly on IRSTD-1K.

<details>
<summary><strong>How we compute mIoU and compare historical predictions</strong></summary>

[The evaluation script](reproduce.py) verifies each checkpoint’s SHA-256, loads it strictly, and runs inference with a batch size of 1. It crops each prediction to the original image size and marks pixels with probability `> 0.5` as foreground. The [metric](evaluation/mIoU.py) divides the total foreground intersection by the total foreground union across the test set.

Recomputing mIoU from the saved probability maps gives **95.1094%** on NUDT-SIRST and **70.0899%** on IRSTD-1K. To compare your run with these maps, provide `result/<dataset>/mat/SDecNet/<image_id>.mat` files containing the probability map `T`.

```bash
python -B reproduce.py --data ./data --history ./result
```

The [reproduction notes](REPRODUCE.md) document checkpoint provenance and mask differences. This evaluation covers single-frame mIoU only. We have not re-evaluated Pd, Fa, or AUC.

</details>

## Quick start

For single-frame evaluation, use an NVIDIA GPU with CUDA-enabled PyTorch, NumPy, SciPy, OpenCV, and Matplotlib. The [environment YAML](Environment/environment.yml) and [Conda package list](requirements.txt) record earlier environments.

**1. Prepare both datasets.** Download [NUDT-SIRST and IRSTD-1K from Baidu Cloud](https://pan.baidu.com/s/19DOSJZTHC0KO-wKyGRSldQ?pwd=mxhe) with access code `mxhe`. Keep the original test splits. Each line in a split file contains one image ID without the `.png` extension.

```text
data/
├── NUDT-SIRST/
│   ├── images/
│   ├── masks/
│   └── img_idx/test_NUDT-SIRST.txt
└── IRSTD-1K/
    ├── images/
    ├── masks/
    └── img_idx/test_IRSTD-1K.txt
```

**2. Evaluate the included weights.** Run this command from the repository root.

```bash
python -B reproduce.py --data ./data
```

The script evaluates both datasets and overwrites the two JSON reports linked in [Results](#results). Historical maps are optional. Use `reproduce.py` for the bundled `best.pth.tar` files because the legacy `test_best.py` expects a different filename.

## Multiframe

**STGBD-Net** accepts five grayscale frames in chronological order and returns logits for the fifth frame. The standalone [PyTorch package](stgbdnet/README.md) runs on CPU or CUDA. This release includes the model and functional tests, but no pretrained multiframe weights. We have not re-evaluated the multiframe benchmarks.

```python
import torch
from stgbdnet import STGBDNet

model = STGBDNet().eval()
clip = torch.randn(1, 1, 5, 256, 256)  # Batch, channel, time, height, width
with torch.inference_mode():
    probability = model(clip).sigmoid()[0, 0, 0]  # Last frame, 256 × 256
```

This example uses random weights to demonstrate the interface. For trained predictions, see the [checkpoint and normalization guide](stgbdnet/README.md#inference-with-a-checkpoint). Single-frame weights have a different output head.

<details>
<summary><strong>Run the CPU tests without a checkpoint</strong></summary>

```bash
python -B -m unittest discover -s tests -p test_stgbdnet.py
```

The tests cover checkpoint loading, rectangular inputs, a training update, and invalid frame counts. The [multiframe guide](stgbdnet/README.md) also documents the original [STD2Net](https://github.com/greekinRoma/STD2Net) implementation and the extra temporal branches it uses.

</details>

## Architecture

The three-stage U-Net refines a coarse response into a pixel mask. At each scale, the network projects features onto normalized gradients. The resulting coefficients determine how much each gradient contributes to the reconstructed feature.

![Three-stage U-Net with coarse, refinement, and fine stages](figs/3UNet.svg)

| Module | Role | Implementation |
| :--- | :--- | :--- |
| **SGDM** | Extracts spatial gradients at the original feature resolution. | [Spatial module](model/SDecNet/FDecM/SDecM.py) |
| **SGDDM** | Preserves fine details as the encoder reduces resolution. | [Downsampling](model/SDecNet/FDecM/SDecD.py) |
| **TGDM** | Compares the current frame with earlier frames to suppress static clutter. | [Temporal module](stgbdnet/TGDM.py) |

<details>
<summary><strong>View the decomposition and temporal fusion diagrams</strong></summary>

The original diagrams use earlier module names. From left to right, the first row shows basis decomposition, SGDM, and SGDDM.

<p align="center">
  <img src="figs/Decomposition.svg" width="31%" alt="Basis decomposition and reconstruction">
  <img src="figs/SDecM.svg" width="31%" alt="Spatial gradient decomposition">
  <img src="figs/SDecD.svg" width="31%" alt="Spatial gradient downsampling">
</p>

The temporal module combines features from all five frames before predicting the final mask.

<p align="center">
  <img src="figs/TDecM.svg" width="80%" alt="Temporal gradient decomposition across five frames">
</p>

</details>

## Training

For **SGBD-Net**, add the original `img_idx/train_<dataset>.txt` files to the [dataset layout](#quick-start). The [training script](train.py) reads `./data` directly and ignores `--dataset_dir` for these datasets. Use a fresh output directory for each run.

```bash
python train.py --model_names SGBDNet --dataset_names NUDT-SIRST \
  --batchSize 4 --seed 42 --save runs/nudt_01

python train.py --model_names SGBDNet --dataset_names IRSTD-1K \
  --batchSize 4 --seed 42 --save runs/irstd_01
```

<details>
<summary><strong>Training schedule and validation scope</strong></summary>

The Adam configuration fixes the run at 400 epochs, overriding `--nEpochs`. The learning rate starts at `5e-4` and drops by a factor of 10 at epochs 200 and 300. The commands use the script’s default seed of 42. The original experimental seed is unconfirmed.

We verified one CUDA training step on each dataset. We have not repeated the full 400-epoch runs. The original script evaluates on the test set during training. For independent evaluation, select checkpoints on a separate validation split.

The paper trains **STGBD-Net** for 20 epochs with five-frame clips and a batch size of 4. See the [multiframe training example](stgbdnet/README.md#training-integration) for last-frame supervision.

</details>

## Citation

```bibtex
@article{hu2026stgbdnet,
  author  = {Hu, Chen and Zhou, Mingyu and Yuan, Shuai and Hu, Hongbo and
             Peng, Zhenming and Pu, Tian and Li, Xiying},
  title   = {{STGBD-Net}: Spatio-Temporal Gradient Basis Decomposition Network
             for Infrared Small Target Detection},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  volume  = {64},
  pages   = {1--14},
  doi     = {10.1109/TGRS.2026.3701189},
  note    = {Article 5006714}
}
```

[MIT License](LICENSE.txt) · [DOI 10.1109/TGRS.2026.3701189](https://doi.org/10.1109/TGRS.2026.3701189)
