# Enveda CASMI 2026 (team MogolTavuk)

Kaggle: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra

```bash
conda env create -f environment.yml && conda activate casmi-2026
pip install -e . && pytest
kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data/raw
```
