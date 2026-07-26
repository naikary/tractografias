# Deep Learning on Brain Tractography Data

Predicting white-matter fiber directions from diffusion MRI spherical-harmonic volumes with a 3D ResNet, and using the trained model to reconstruct full brain tractograms.

## Overview

Tractography reconstructs the brain's white-matter fiber pathways (streamlines) from diffusion-weighted MRI by inferring the local orientation of water diffusion in brain tissue. Classical methods — the diffusion tensor model (DTI) and constrained spherical deconvolution (CSD) — rely on hand-built rules and struggle in regions with crossing or branching fibers.

This project explores a deep-learning alternative: a 3D convolutional neural network that learns to predict the local propagation direction of a streamline directly from a small neighborhood of spherical harmonic (SH) diffusion coefficients, and uses that model to generate synthetic tractograms end to end. It is inspired by Yang et al. (2025), *"Deep learning-based diffusion MRI tractography: Integrating spatial and anatomical information"* (NeuroImage), and reimplements a simplified, spatial-only version of their idea (a 3D CNN without the Transformer context module) as a course project.

Two datasets were used:
- **TractoInferno** (Poulin et al., 2022) — real in-vivo clinical dMRI data, 4 subjects for training (sub1089, sub1142, sub1203, sub1221) and 1 held out for testing (sub1115).
- **ISMRM 2015 Tractography Challenge** — synthetic diffusion data with a known ground-truth tractogram, used as a controlled benchmark where train and test subject are the same.

## Approach

**Data pipeline**
1. Subjects are organized into `train/`, `valid/`, and `test/` split folders, each containing per-subject SH volumes (`*_sh.nii.gz`, 28 spherical-harmonic coefficients per voxel), a white-matter mask (`mask_wm.nii.gz`), and reference streamlines (`.trk` for TractoInferno, `.tck` for ISMRM 2015). SH volumes for TractoInferno were also regenerated with MRTrix to compare against the dataset's original files.
2. Training examples are built from consecutive point pairs `(p, q)` along each ground-truth streamline: the target is the normalized direction vector `u = (q - p) / ||q - p||`, and the input is a `3x3x3x28` neighborhood of SH coefficients centered on the voxel containing `p` (reshaped to `28x3x3x3` for Conv3D). Roughly 1–1.2 million local volumes were extracted per training run, with per-bundle sampling quotas weighted by each bundle's streamline count.

**Model**
- A 3D ResNet (`ResNet3D`) built from `Conv3d` + `BatchNorm3d` + `ReLU` residual blocks (`ResidualBlock3D`) with 3D dropout for regularization, an adaptive average-pooling head, and a final fully-connected layer producing a 3D direction vector (L2-normalized output).
- Loss: cosine-similarity-based direction loss (`1 - cos_sim`) between predicted and ground-truth unit direction vectors.
- Training: Adam optimizer, learning rate `1e-3`, batch size 64, dropout 0.1, 10 epochs.

**Streamline generation (inference)**
- Seeds are sampled inside the white-matter mask (uniformly, or weighted by a track-density image computed from the ground-truth streamlines).
- From each seed, the model iteratively predicts the next-step direction from the local SH neighborhood, with direction smoothing against the previous step and stopping criteria: exiting white matter, exiting the SH volume, a turning angle greater than 45 degrees, or reaching the 200 mm / 200-step limit. Streamlines shorter than 10 steps are discarded.
- Generated streamlines are packaged into a `.tck` tractogram (via `nibabel`) for visualization in MRTrix, and compared against DTI reconstructions and the curated ground truth.
- Model quality was also assessed quantitatively with a symmetric mean Direct-Flip Distance (DFD) between resampled predicted and ground-truth streamlines.

## Tech Stack

- **Python**
- **PyTorch** (`torch`, `torch.nn`, `torch.nn.functional`, `torch.utils.data`) — 3D CNN/ResNet model, training loop, GPU inference
- **NiBabel** (`nibabel`) — reading/writing `.trk`/`.tck` tractograms and NIfTI SH/mask volumes, affine transforms between world and voxel space
- **NumPy** — neighborhood extraction, direction math, streamline resampling and distance metrics
- **MRTrix3** (external tool) — computing spherical harmonic volumes and white-matter masks from diffusion data, and visualizing tractograms
- Standard library: `os`, `glob`, `time`, `math`, `random`

Hardware used: NVIDIA GeForce RTX 3050 (6GB), CUDA 13.0.

## Results

- **ISMRM 2015 (synthetic):** training loss decreased from 0.567 to 0.468 over 10 epochs (~21 min). From 100,000 seeds, 89,546 streamlines were generated, of which 10,336 reached the maximum step count without being cut off; the dominant stopping reason was stepping outside white matter. The reconstructed tractogram showed a coherent internal structure when compared to the DTI baseline and curated reference, though with noticeable noise in individual streamlines.
- **TractoInferno (in-vivo, subject sub1115):** training loss decreased from ~0.69 to ~0.56–0.60 over 10 epochs (~25–34 min, depending on original vs. MRTrix-regenerated SH files). Using MRTrix-regenerated SH volumes produced substantially more complete streamlines (39,290 of 89,354 generated) than the dataset's original SH files (4,478 of 48,953), and visually more anatomically coherent tractograms.
- Overall, the model was able to reconstruct anatomically recognizable brain structures in axial, sagittal, and coronal views, showing that a purely local (neighborhood-based) deep learning model can capture meaningful diffusion patterns. Results were **not** competitive with classical DTI/CSD reconstructions and did not reach the benchmark performance reported by Yang et al. (2025) (whose full model, including a Transformer context module, reached a Dice score of 0.646 vs. 0.014 for a purely local variant) — the main limitation identified was the lack of long-range/contextual information, causing most streamlines to terminate early upon exiting white matter. Random uniform seed placement (rather than density-weighted seeding) was also identified as a likely contributor to incomplete, less anatomically-prioritized reconstructions.

## How to Run

The code was developed and run locally against subject data organized as:
```
run/
├── train/<subject_id>/  (*_sh.nii.gz, *wm.nii.gz, *.tck or *.trk bundles)
├── valid/<subject_id>/
└── test/<subject_id>/
```

1. Install dependencies: `pip install -r requirements.txt`
2. Install [MRTrix3](https://www.mrtrix.org/) separately (used to generate SH volumes / white-matter masks from raw diffusion data, and to visualize output `.tck` tractograms).
3. Update `BASE_ROOT` (and the model/output save paths) in `PTI_ProyectoFinal_Notebook_GACG_NPMV.py` to point at your local data directory.
4. Run the script (or the equivalent `PTI_ProyectoFinal_Codigo_GACG_NPMV.ipynb` notebook) end to end: it will index subjects per split, build the training set of local SH neighborhoods, train the `ResNet3D` model, then generate and evaluate predicted tractograms for the test subject(s).

Note: file paths in the original script are hard-coded to the authors' local machines and will need to be adapted to run elsewhere.

## Team / Author

This was a team final project for the *Procesamiento y Tratamiento de Imágenes* (Image Processing and Treatment) course, Maestría en Cómputo Estadístico, Centro de Investigación en Matemáticas (CIMAT), advised by Dr. Miguel Álvarez Carmona and Dr. Ángel Ramón Aranda Campos.

- **Naikary Paloma Martínez Velázquez**
- **Gilberto Alejandro Camarillo García**

Both team members jointly contributed to the literature review, model implementation, data processing, training/evaluation, and results analysis; per the project's RACI matrix, model implementation and data processing were primarily led by Gilberto, with Paloma additionally leading results analysis and report writing.
