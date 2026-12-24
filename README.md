# WS-SRNet

[**Super-Resolution Model Based on Wavelet Domain Loss for Improving Wind Speed Forecasting Accuracy**](https://doi.org/10.3745/TKIPS.2024.13.12.710)

Wonji Jo, Sung-wook Park, Yong-seok Kim, Se-hoon Jung, and Chun-bo Sim

*The Transactions of the Korea Information Processing Society*, **13**(12), 710–718 · December 2024

[Paper](https://doi.org/10.3745/TKIPS.2024.13.12.710) · [PDF](https://tkips.kips.or.kr/digital-library/manuscript/file/101754/07-24M-05-052R-%EC%A1%B0%EC%9B%90%EC%A7%80_710-718.pdf) · [Training](#training) · [Evaluation](#evaluation) · [Results](#results) · [BibTeX](#citation)

WS-SRNet reconstructs wind images at **5× spatial resolution** (10 km to 2 km per pixel) using a GAN trained with wavelet-domain, adversarial and perceptual losses.

[![WS-SRNet generator with dense blocks, three channel instance residual blocks and a reconstruction module](assets/ws-srnet.png)](assets/ws-srnet.png)

<sub>[Figure 2](https://doi.org/10.3745/TKIPS.2024.13.12.710) · Jo et al. (2024), TKIPS. Extracted from the paper as a PNG under [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/).</sub>

The [released generator](models/modules/architecture.py#L230-L281) uses three channel instance residual blocks (CIRBs) for feature refinement. The additional CIRB shown at the end of Figure 2(c) is commented out in the released code.

## Environment

The paper reports Python 3.9.19, PyTorch 2.4.0, CUDA 11.8, cuDNN 8.7.0 and an RTX 3090 Ti (24 GB) on Ubuntu 20.04.6 LTS. The configurations select GPU 0.

Run these commands from the repository root in a dedicated Python 3.9 environment. The torchvision version follows the [PyTorch compatibility instructions](https://pytorch.org/get-started/previous-versions/). The remaining dependencies are unpinned.

```bash
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy opencv-python lmdb PyWavelets piq matplotlib tqdm tensorboardX
```

## Dataset

The study used 4,326 image pairs from the NREL WIND Toolkit. Wind speed and direction at 100 m were sampled every four hours over 2007–2013 to derive eastward and northward wind components.

Prepare three-channel images with matching filenames. The [loader](data/LRHR_dataset.py) pairs files by sorted order. Each split needs both LR (20 × 20) and HR (100 × 100) images.

```text
WSdata/
├── train/
│   ├── LR/
│   └── HR/
├── val/
│   ├── LR/
│   └── HR/
└── test/
    ├── LR/
    └── HR/
```

The paired images, original split lists and trained weights are not included. For a different data location, edit `dataroot_LR` and `dataroot_HR` in both configurations below.

## Training

The [paper configuration](options/train/train_WGSR_WS-SRNet_paper.json) selects `WS_SRNet`, one level of the sym7 wavelet transform and a target of 21,600 training steps. A fresh run renames any existing experiment directory with the same name before creating a new one.

```bash
python train.py -opt options/train/train_WGSR_WS-SRNet_paper.json
```

Training writes the final generator to `experiments/WS_SRNet_paper/experiments/WGSR_1level_G_WS_SRNet_paper/models/latest_G.pth`.

## Evaluation

The [test configuration](options/test/test_options.json) loads the final generator above. To evaluate another compatible checkpoint, set `path.pretrain_model_G` to its path.

```bash
python test_final.py -opt options/test/test_options.json
```

Outputs go to `results/WS_SRNet_test/`. The [evaluation script](test_final.py#L53-L72) removes a five-pixel border and computes RMSE on image values normalized to [0, 1]. This score has no wind-speed unit.

Use the two configurations linked above together. Historical variants that select `ComplexUNet` require a generator absent from the [released model factory](models/networks.py#L112-L135).

## Results

Table 3 of the [paper](https://doi.org/10.3745/TKIPS.2024.13.12.710) reports the following scores. Compared with the RRDBNet baseline, WS-SRNet improved PSNR by 9.57% and SSIM by 21.20%, and reduced RMSE by 21.05%.

| Generator | PSNR ↑ (dB) | SSIM ↑ | RMSE ↓ |
|---|---:|---:|---:|
| RRDBNet | 22.670 | 0.566 | 0.076 |
| SRResNet | 22.080 | 0.541 | 0.082 |
| WS-SRNet without refinement | 23.800 | 0.647 | 0.067 |
| WS-SRNet with RRDB replacing the dense block | 22.573 | 0.532 | 0.077 |
| **WS-SRNet** | **24.839** | **0.686** | **0.060** |

## Citation

```bibtex
@article{jo2024windsr,
  title   = {Super-Resolution Model Based on Wavelet Domain Loss for Improving Wind Speed Forecasting Accuracy},
  author  = {Jo, Wonji and Park, Sung-wook and Kim, Yong-seok and Jung, Se-hoon and Sim, Chun-bo},
  journal = {The Transactions of the Korea Information Processing Society},
  volume  = {13},
  number  = {12},
  pages   = {710--718},
  year    = {2024},
  doi     = {10.3745/TKIPS.2024.13.12.710}
}
```

## Acknowledgements

The Rural Development Administration supported this research under project RS-2024-00332198.
