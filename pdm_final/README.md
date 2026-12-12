# Adaptive Predictive Maintenance and Failure Warning System
NASA C-MAPSS (FD001-FD004) · anomaly detection · RUL prediction · failure-risk classification · adaptive fused risk score · SHAP explanations · maintenance recommendation · Streamlit dashboard · Jupyter notebook.

## Folder layout
```
pdm_final/
  data/        <- put the 12 NASA files here (train_/test_/RUL_ for FD001-FD004)
  src/         <- the code (one file per job)
  models/      <- created by training
  outputs/     <- created by training (tables, plots, metrics)
  app.py                      <- interactive dashboard
  PdM_Full_Walkthrough.ipynb  <- step-by-step notebook for explaining
  REVIEW_GUIDE.md             <- how to present + likely questions
```

## One-time setup (Windows PowerShell, inside this folder)
```
python -m pip install -r requirements.txt
python src/train_all.py
```
Training all four subsets takes a few minutes. After that you never need the terminal again for the demo.

## Run
- Dashboard: `python -m streamlit run app.py`
- Notebook:  `python -m notebook`  then open `PdM_Full_Walkthrough.ipynb` and press Shift+Enter down the cells.

Models trained with an older version of this project are NOT compatible - always retrain with `python src/train_all.py` after unzipping.

## Data
Download C-MAPSS from NASA's prognostics data repository and copy the 12 `.txt` files into `data/`.
