# WS-SRNet: Wavelet Domain Loss-Based Super-Resolution for Wind Speed Forecasting
 
> **Published in:** TKIPS Vol.13, No.12, December 2024, pp.710-718  
> **DOI:** [10.3745/TKIPS.2024.13.12.710](https://doi.org/10.3745/TKIPS.2024.13.12.710)
 
GAN-based SR model that upscales wind speed images from **10 km/pixel → 2 km/pixel**, built on the WGSR framework with an improved generator. Achieves **+9.57% PSNR, +21.20% SSIM, −21.05% RMSE** over the WGSR baseline (RRDBNet).
 
---
 
## Method
 
The generator consists of three modules:
 
```
LR Image → [Feature Extraction] → [Feature Refinement] → [Reconstruction] → HR Image
             Dense Block + IN        CIRB + Channel Attn    Transposed Conv
```
 
- **Feature Extraction** — Dense Block with Instance Normalization (replaces Batch Norm to suppress GAN artifacts)
- **Feature Refinement** — Channel Instance Residual Block (CIRB) with CBAM-based channel attention
- **Reconstruction** — Transposed convolution upscaling + CIRB for artifact-free HR output
 
Loss: `L_G = L_SWT + λ_adv · L_adv + λ_perc · L_perc` (wavelet domain + adversarial + DISTS perceptual)
 
---
 
## Results
 
| Model | PSNR ↑ | SSIM ↑ | RMSE ↓ |
|---|---|---|---|
| RRDBNet (baseline) | 22.670 | 0.566 | 0.076 |
| SRResNet | 22.080 | 0.541 | 0.082 |
| Ours w/o Refinement | 23.800 | 0.647 | 0.067 |
| Ours (DB→RRDB) | 22.573 | 0.532 | 0.077 |
| **WS-SRNet (Ours)** | **24.839** | **0.686** | **0.060** |
 
---
 
## Dataset
 
NREL WIND Toolkit — 4,326 HR-LR pairs (100×100 HR / 20×20 LR), 4-hour intervals 2007–2013, `ua` and `va` wind components at 100m height.
 
---
 
## Setup
 
```bash
git clone https://github.com/your-repo/WS-SRNet.git
pip install -r requirements.txt
python train.py --dataset_dir ./dataset --wavelet sym7 --learning_rate 1e-4 --total_steps 21600
python evaluate.py --checkpoint ./checkpoints/best.pth --metrics psnr ssim rmse
```
 
**Environment:** PyTorch 2.4.0 · Python 3.9 · CUDA 11.8 · RTX 3090 Ti
 
---
 
## Citation
 
```bibtex
@article{jo2024windsr,
  title   = {Super-Resolution Model Based on Wavelet Domain Loss for Improving Wind Speed Forecasting Accuracy},
  author  = {Jo, Wonji and Park, Sung-wook and Kim, Yong-seok and Jung, Se-hoon and Sim, Chun-bo},
  journal = {The Transactions of the Korea Information Processing Society},
  volume  = {13}, number = {12}, pages = {710--718}, year = {2024},
  doi     = {10.3745/TKIPS.2024.13.12.710}
}
```
 
 
