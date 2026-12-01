# Eradiate Workshop 2026 − Training material

## Getting started

- Get [miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main)
- Initialize your environment: `conda env create --file environment.yml`
- Activate the environment: `conda activate eradiate-training-20261202`
- Check your Eradiate installation: `eradiate sys-info`
- Download the support data: `eradiate data install core`
- Download the tutorial data (about 340 MB download, 610 MB on disk): `python download_data.py`
- Launch a Jupyter Lab session: `jupyter lab`

## Notebooks

| Notebook | Eradiate | Absorption database |
|---|---|---|
| [`simulation_1D/simulation_1D.ipynb`](simulation_1D/simulation_1D.ipynb) | 1.3.1 | `komodo` |
| [`hyperspectral_reflectance/hyperspectral_reflectance.ipynb`](hyperspectral_reflectance/hyperspectral_reflectance.ipynb) | 1.3.1 | `panellus` |
| [`fluorescence/fluorescence_disort.ipynb`](fluorescence/fluorescence_disort.ipynb) | 1.3.1 | `komodo` |
| [`ATCOR/atcor.ipynb`](ATCOR/atcor.ipynb) | 1.3.1 | `panellus` |
| [`adjacency/adjacency.ipynb`](adjacency/adjacency.ipynb) | 1.3.1 | `mycena` |
| [`canopy/canopy.ipynb`](canopy/canopy.ipynb) | 1.3.1 | `mycena` |
| [`3D_clouds/3d_clouds.ipynb`](3D_clouds/3d_clouds.ipynb) | 1.3.1 | `komodo` |
| [`nighttime/nighttime.ipynb`](nighttime/nighttime.ipynb) | 1.3.1 | `komodo` |
| [`algeria_5/algeria_5.ipynb`](algeria_5/algeria_5.ipynb) | 1.3.1 | `komodo` |
| [`global_simulation/global_simulation.ipynb`](global_simulation/global_simulation.ipynb) | `next` branch | `komodo` |

Notes:

* `komodo` is part of the `core` data list; install the other absorption databases with
  `eradiate data install panellus` (790 MB) and `eradiate data install mycena` (87 MB).
* The global simulation needs the `next` branch of Eradiate (current published releases miss critical optimizations without which simulations cannot completed within a reasonable time).
