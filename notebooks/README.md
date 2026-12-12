# Notebooks

Put your exported Kaggle notebooks here (Kaggle: **File → Download notebook**). They hold the exact cells that were run:

| File to add | What it contains |
|---|---|
| `01_lisa_bdd_training.ipynb` | `notebook50399bfdb5`: LISA conversion (with the background/negative handling), BDD copy, data yamls, the 3-hour training run and the evaluation cell |
| `02_bdd_conversion.ipynb` | `notebook3145c4dade`: BDD100K subset conversion (`scripts/bdd_to_yolo.py` is a script version of the same logic) |
| `03_waymo_checks.ipynb` | `Traffic_light_Detection`: Waymo front-camera frame extraction and inference checks. **Clear all cell outputs before committing**, so no Waymo frames are embedded |

Before committing a notebook, check that its outputs contain no Waymo frames and no tokens or private paths.
