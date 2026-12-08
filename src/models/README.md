# Trained model

This folder holds the trained model, but the files are **not committed**: `prepare.py` rebuilds them from
`data/` in about 5 seconds the first time the system starts (`python main.py`), and again whenever the data file
or the scikit-learn version changes. Training is deterministic (seed 42), so a fresh clone gets the same model.

| File | What it is |
|---|---|
| `model.joblib` | The selected Random Forest (100 trees, `min_samples_leaf=5`) in a scikit-learn pipeline with imputation and one-hot encoding, fitted on all development cells |
| `predictions.csv` | Class, class probabilities and confidence for every grid cell; development cells get out-of-fold predictions from 5-fold block cross-validation |
| `meta.json` | SHA-256 of the data file, scikit-learn version, label version, out-of-fold macro-F1 and cell counts |

To rebuild by hand: `python prepare.py` (from `src/`). Expected out-of-fold macro-F1: 0.4292 with the default
v2 label and 0.3692 with the v1 label. Inside Docker the model is trained once at image build time.
