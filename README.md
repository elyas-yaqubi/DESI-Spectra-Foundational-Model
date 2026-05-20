# DESI Spectra Foundation Model

A unimodal transformer foundation model for DESI astrophysical spectra, trained with masked-token prediction. Takes raw flux arrays as input and produces redshift predictions and spectral reconstructions.

Built for Physics 303 / CS 486 at the University of San Francisco.

---

## Model Overview

The model is an 8-layer, 512-dimensional encoder-only transformer (~25M parameters) trained on ~95,000 DESI EDR SV3 galaxy and quasar spectra from the [Multimodal Universe](https://huggingface.co/MultimodalUniverse) dataset.

**Key design contributions over AION-1:**
- **Approach A** — Jointly-trained MLP redshift head. The encoder weights are shaped by the redshift loss every step, forcing redshift into the representation space rather than bolting it on post-hoc.
- **Approach B** — Always-masked redshift token. The redshift token is masked on every training example, requiring the model to reconstruct z from spectral context every step.

**Training:** 50,000 steps, batch size 256, cosine LR decay from 1e-3, BF16 mixed precision on an A100 80GB.

---

## Results

Evaluated on 5,000 held-out DESI spectra using masked inference (5 forward passes averaged):

| Metric | Value |
|--------|-------|
| σ_NMAD | 0.027 |
| η_0.15 (inlier rate) | 89.1% |
| bias | -0.0005 |

**Note on inference mode:** This model uses masked inference — redshift is predicted by averaging over 5 random masked forward passes rather than a single unmasked pass. This matches the training distribution (75% block masking) and is required for accurate predictions. Unmasked inference degrades performance significantly due to train/eval distribution mismatch, which is a known property of MAE-style models.

---

## Repository Structure

```
main.ipynb          # Full training pipeline
eval.ipynb          # Standalone evaluation notebook
outputs/
  checkpoints/
    ckpt_best.pt    # Best checkpoint (saved by val z_loss)
  redshift_eval.png
  reconstruction.png
  eval_results.json
```

---

## Running Inference

### Quick start — run eval.ipynb

Open `eval.ipynb` and run all cells. It will:
1. Load the model from `outputs/checkpoints/ckpt_best.pt`
2. Download the DESI dataset and build the validation split
3. Run masked inference evaluation
4. Save `redshift_eval.png`, `reconstruction.png`, and `eval_results.json` to `outputs/`

### Manual inference

```python
import torch
import numpy as np

# Load model (see eval.ipynb for full class definitions)
ckpt = torch.load('path/to/ckpt_best.pt', map_location='cpu', weights_only=False)
cfg  = ckpt['config']
model = SpectraFoundationModel(cfg)
state_dict = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
model.load_state_dict(state_dict)
model.eval()

# Prepare input: flux array of shape (7781,), cropped/padded and median-normalized
# patches: (1, 300, 26) — reshape flux into 300 patches of 26 pixels
# patch_valid: (1, 300) — mean inverse-variance per patch (1.0 if all pixels valid)

# Redshift prediction — average over N masked forward passes
N_SAMPLES = 5
preds = []
with torch.no_grad():
    for _ in range(N_SAMPLES):
        out = model(patches, patch_valid)
        preds.append(out['z_pred'].item())
z_pred = np.mean(preds)

# Reconstruction — single forward pass with random masking
with torch.no_grad():
    out = model(patches, patch_valid)
mask  = out['spectral_mask']          # (1, 300) bool — which patches were masked
recon = out['recon']                   # (1, 300, 26) — patch-normalized predictions

# Denormalize reconstruction to flux space
patch_mean = patches.mean(dim=-1, keepdim=True)
patch_std  = patches.std(dim=-1,  keepdim=True).clamp(1e-6)
recon_flux = recon * patch_std + patch_mean
```

### Input preprocessing

```python
def prepare_spectrum(flux, ivar, spectrum_len=7781, patch_size=26, n_patches=300):
    # Crop or zero-pad to spectrum_len
    if len(flux) >= spectrum_len:
        flux = flux[:spectrum_len]
        ivar = ivar[:spectrum_len]
    else:
        pad  = spectrum_len - len(flux)
        flux = np.pad(flux, (0, pad))
        ivar = np.pad(ivar, (0, pad))

    # Median normalization
    valid = ivar > 0
    med   = np.median(np.abs(flux[valid])) if valid.sum() >= 10 else 1.0
    flux  = np.clip(flux / max(med, 1e-10), -10.0, 10.0)
    flux[~valid] = 0.0

    # Pad to n_patches * patch_size = 7800
    padded_len = n_patches * patch_size
    flux_p  = np.zeros(padded_len, dtype=np.float32); flux_p[:spectrum_len]  = flux
    valid_p = np.zeros(padded_len, dtype=np.float32); valid_p[:spectrum_len] = valid.astype(np.float32)

    patches     = torch.from_numpy(flux_p.reshape(n_patches, patch_size)).unsqueeze(0)
    patch_valid = torch.from_numpy(valid_p.reshape(n_patches, patch_size).mean(axis=1)).unsqueeze(0)
    return patches, patch_valid
```

---

## Training from Scratch

1. Install dependencies:
   ```bash
   pip install torch datasets transformers accelerate matplotlib numpy tqdm
   ```

2. Open `main.ipynb`, uncomment the training call at the bottom of the Training cell, and run all cells.

3. On a remote GPU (recommended A100), convert and run:
   ```bash
   jupyter nbconvert --to script main.ipynb
   nohup python3 main.py > training.log 2>&1 &
   ```

Training takes ~13 hours on an A100 for 50k steps over 95k spectra.

---

## Metrics

- **σ_NMAD** — 1.4826 × median|Δz/(1+z) − median(Δz/(1+z))|. Robust scatter; lower is better.
- **η_0.15** — Fraction of predictions with |Δz/(1+z)| > 0.15. Catastrophic outlier rate; lower is better. Reported as inlier rate (1 − η_0.15) in results above.
- **bias** — median(Δz/(1+z)). Systematic offset; closer to zero is better.
