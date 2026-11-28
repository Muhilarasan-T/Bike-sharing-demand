# Bike-Sharing Rental Demand Prediction

End-to-end regression project using the supplied `Dataset.csv` to estimate hourly bike rental demand (`cnt`).

## Project files

- `Bike_Sharing_Rental_Demand.ipynb` — corrected notebook covering data understanding, cleaning, EDA, feature engineering, chronological split, preprocessing, model training/tuning, evaluation and artifact saving.
- `Dataset.csv` — supplied dataset (unchanged).
- `app.py` — Streamlit prediction interface.
- `deployment_artifacts/` — trained pipeline, feature list and hold-out metrics.
- `train_artifact.py` — reproducible script to build the deployment model without running the notebook's full tuning workflow.

## Setup (Windows PowerShell)

```powershell
cd path\to\bike_project
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the notebook

```powershell
jupyter notebook
```

Open `Bike_Sharing_Rental_Demand.ipynb` and run all cells from top to bottom. Keep `Dataset.csv` in the same folder. The notebook uses time-ordered training and test data. Model selection is based on time-series cross-validation within the training period; the final hold-out test period is used for final evaluation.

The hyperparameter search is intentionally compact so it can run on a typical laptop. Increase `n_iter` and/or the number of time-series folds only if you have enough compute time.

## Run the Streamlit app

The zip already includes a trained deployment artifact. To rebuild it from the CSV:

```powershell
python train_artifact.py
```

Then start the app:

```powershell
streamlit run app.py
```

## Important limitations and data notes

- The supplied dataset covers 2011–2012. Predictions for dates outside this period are extrapolations and should not be treated as reliable forecasts without newer data and revalidation.
- The supplied `season` label `springer` is retained exactly as found; verify its meaning with the dataset provider before renaming it.
- The `weekday` column follows Sunday=0 through Saturday=6. The app converts the selected date to that convention.
- `casual` and `registered` are excluded from predictors because their sum is the target `cnt` (target leakage).
- The app asks the user to select holiday and working-day status; these should be checked against the selected date.
- The deployment artifact is a Random Forest starter pipeline trained with the same feature schema. Running the notebook performs its separate model comparison and may save a tuned model over these artifacts.
- The notebook has been syntax-checked and its data/model workflow was exercised during preparation. A full end-to-end notebook execution was interrupted by plotting/runtime limitations in this environment; run all cells locally after installing `requirements.txt` and inspect the displayed metrics before submission.
