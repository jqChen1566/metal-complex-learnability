# Learnability of Metal-Complex Properties across 3d–5f Series

Code and derived data for the manuscript:

> How Orbital Labels and Training Size Shape Transfer between Metal Series

The repository contains the analysis pipeline, graph-neural-network benchmarks,
quantum-chemical recomputation scripts, and the derived data behind the
manuscript figures. Raw public datasets are not redistributed; they are obtained
from their original sources and referenced in the manuscript.

## What is included

| Path | Contents |
|---|---|
| `code/` | Composition-model pipeline: data extraction, random forest and MLP training, decomposition, robustness, uncertainty, five-series transfer, and differentiable inverse design |
| `gnn/` | Graph construction, SchNet/DimeNet++/CC-Schnet training, SOAP and frozen-feature baselines, and information decomposition |
| `data_prep/` | Polarizability, node-level, edge-level, RDKit and composition-baseline preparation |
| `qc_recompute/` | ORCA input generation and parsing for label reproduction and multi-reference anchors |
| `figures/` | Small derived tables and data behind the manuscript figures |
| `docs/` | Data layout, environment variables, step-by-step reproduction notes, and the code manual (`manual.md`) |

## Data

The three public datasets are:

- **LnQM** — lanthanoid complexes with quantum-chemical labels.
- **tmQM** — transition-metal complexes (3d, 4d and 5d series).
- **AcQM** — actinide complexes (5f series).

Download them from the sources cited in the manuscript and place them under a
single data root. The code reads paths from environment variables:

```bash
export METAL_ML_DATA=/path/to/data
export METAL_ML_RESULTS=/path/to/results
export LNQM_H5=/path/to/lnqm.h5
export GRAPH_DIR=/path/to/graph/data
```

The expected directory layout and file schemas are described in
`docs/data_layout.md`.

The archived data and code release, including the Supporting Information data
package (`SI_data/`), is available from Zenodo:
https://doi.org/10.5281/zenodo.25267029.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The graph models use PyTorch Geometric. The MACE-OMol baseline requires its own
upstream package and pretrained weights; see `docs/reproduction.md`. A SpookyNet
interface is retained in the code for development but was not used in the
reported results.

## Quick start

```bash
# 1. Extract and align the property tables
python code/extract_properties.py
python code/extract_tmqm_45d.py
python code/align_acqm.py

# 2. Fit the composition models and run the analyses
python code/train_composition_models.py --models both
python code/decomposition_analysis.py
python code/robustness.py
python code/uncertainty.py
python code/diagnostics.py
python code/model_families.py

# 3. Five-series transfer and design experiments
python code/five_series.py
python code/transfer.py
python code/design_benchmark.py
python code/design_rebacktest.py
```

The full sequence, including graph-model and quantum-chemical steps, is in
`docs/reproduction.md`.

## Figure data

The small derived tables behind the manuscript figures are included under
`figures/fig1/data_raw`, `figures/main/data_raw`,
`figures/fig2_10/data_raw` and `figures/label_audit/data_raw` (label-audit,
matched-level 4f pilot, PBE0 cross-check and 5f stability-verdict tables, and
covalency tables behind Figures 2, 6 and S4).
These are processed values, not raw quantum-chemical outputs.

## Outputs

All analysis scripts write to the directory given by `METAL_ML_RESULTS`. The
default is `results/` at the repository root.

## Citation

If you use this code, please cite the manuscript above. A journal reference and
DOI will be added after publication.

## License

MIT License. See `LICENSE`.

## Maintainer

Jianqi Chen (@jqChen1566), Jinan University.
