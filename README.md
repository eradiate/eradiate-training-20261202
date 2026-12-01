# Eradiate Workshop 2026 − Training material

## Getting started

- Get [miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main)
- Initialize your environment: `conda env create --file environment.yml`
- Activate the environment: `conda activate eradiate-training-20261202`
- Check your Eradiate installation: `eradiate sys-info`
- Download the support data: `eradiate data install core`
- Download the training data (about 340 MB download, 610 MB on disk): `python download_data.py`
- Launch a Jupyter Lab session: `jupyter lab`

## Notebooks and run times

Run times of the complete notebooks, measured on a laptop with an AMD Ryzen 7 PRO 8840U
(8 cores, 16 threads) and 32 GB of memory. The CPU time is summed over all threads; the
Monte Carlo (Mitsuba) parts run in parallel, the CDISORT parts on a single thread.

| Notebook | Eradiate | Wall time | CPU time | Absorption database |
|---|---|---|---|---|
| [`simulation_1D/simulation_1D.ipynb`](simulation_1D/simulation_1D.ipynb) | 1.3.1 | 10 min | 1 h 6 min | `komodo` |
| [`hyperspectral_reflectance/hyperspectral_reflectance.ipynb`](hyperspectral_reflectance/hyperspectral_reflectance.ipynb) | 1.3.1 | 12 min | 12 min | `panellus` |
| [`fluorescence/fluorescence_disort.ipynb`](fluorescence/fluorescence_disort.ipynb) | 1.3.1 | 33 s | 36 s | `komodo` |
| [`ATCOR/atcor.ipynb`](ATCOR/atcor.ipynb) | 1.3.1 | 8 min | 9 min | `panellus` |
| [`adjacency/adjacency.ipynb`](adjacency/adjacency.ipynb) | 1.3.1 | 2 min | 14 min | `mycena` |
| [`canopy/canopy.ipynb`](canopy/canopy.ipynb) | 1.3.1 | 2 min | 21 min | `mycena` |
| [`3D_clouds/3d_clouds.ipynb`](3D_clouds/3d_clouds.ipynb) | 1.3.1 | 6 min | 1 h 0 min | `komodo` |
| [`nighttime/nighttime.ipynb`](nighttime/nighttime.ipynb) | 1.3.1 | 4 min | 45 min | `komodo` |
| [`global_simulation/global_simulation.ipynb`](global_simulation/global_simulation.ipynb) | `next` branch | 31 min | 4 h 51 min | `komodo` |

Notes:

* `komodo` is part of the `core` data; install the others once with
  `eradiate data install panellus` (790 MB) and `eradiate data install mycena` (87 MB).
* The global simulation needs the `next` branch of Eradiate, with the kernel built from the
  `main` branch of Eradiate Mitsuba, which contains the fix of the memory leak in repeated
  runs (the v0.6.1 release tag is not compatible with `next`).
