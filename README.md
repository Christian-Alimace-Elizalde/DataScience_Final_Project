# 🌾 Rice Yield Predictor – Western Visayas
CS 105 ML Final Project (ISAT-U CCI) · Dataset **S2** (synthetic) · Task: regression (`yield_tons_per_ha`)

> Educational use only. The data are synthetic; predictions are not real agricultural advice.

## Structure
| Path | Purpose |
|---|---|
| `notebooks/rice_yield_ml_pipeline.ipynb` | EDA, preprocessing, model comparison, tuning, evaluation, interpretability |
| `features.py` | **Part 1 – Preprocessing:** imputer, winsorizer, feature engineering, `make_pipe()` (used by training **and** app) |
| `train.py` | **Part 2 – Training:** model comparison, tuning, test evaluation, saves `models/` (`python train.py`, or `--quick` to smoke-test) |
| `app.py` | **Part 3 – Deployment:** Streamlit web app (Predict + About the Model) |
| `models/` | `rice_yield_model.joblib` (full pipeline) and `model_meta.json` |
| `data/` | `S2_rice_yield_western_visayas.csv` |
| `figures/` | Plots used in the report/app |

## Run locally

### Requirements
- **Python 3.12 or 3.13** (tested on 3.13). Very new versions such as 3.15 may not have ready-made packages yet.
- On Windows, install Python from <https://www.python.org/downloads/windows/>. Pick a **"Windows installer (64-bit)"** link (source-only releases have no installer), and on the first screen **tick "Add python.exe to PATH"**.
- Open the **`rice_app`** folder itself in VS Code (*File → Open Folder*), not the folder above it.

### Windows (PowerShell / VS Code terminal)
Run each line **one at a time** and press Enter after each one:
```powershell
python --version                              # should print Python 3.12.x or 3.13.x
python -m venv .venv                          # create the virtual environment (first time only)
.\.venv\Scripts\Activate.ps1                  # activate it: "(.venv)" appears in the prompt
python -m pip install -r requirements.txt     # install packages (first time only, a few minutes)
python -m streamlit run app.py                # start the app
```
The app opens at **http://localhost:8501**. If Streamlit asks for an email the first time, just press **Enter**. Press **Ctrl+C** in the terminal to stop the app.

**Next time**, you only need:
```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Troubleshooting (Windows)
| Problem | Fix |
|---|---|
| `Python was not found; run without arguments to install from the Microsoft Store…` or `python` / `py` is not recognized | Python isn't installed or isn't on PATH. Install it as described above, then go to **Settings → Apps → Advanced app settings → App execution aliases** and turn **off** `python.exe` and `python3.exe`. Close and reopen VS Code. |
| `.venv\Scripts\activate … could not be loaded` / `Activate.ps1 is not recognized` | The `.venv` folder wasn't created (usually because Python didn't work), or you're in the wrong folder. Run `dir`: you should see `app.py`. Then run `python -m venv .venv` again. |
| `running scripts is disabled on this system` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. |
| `Cannot find path …\rice_app\rice_app` | You're already inside `rice_app`, so skip `cd rice_app`. |
| `pip` or `streamlit` is not recognized | Use `python -m pip …` and `python -m streamlit …`, and make sure `(.venv)` is showing. |
| `venv: error: unrecognized arguments` | Several commands were pasted onto one line. Run them one at a time. |
| App shows **"The model could not be loaded"** | The model file may be damaged (e.g., by unzipping or OneDrive syncing) or saved with different package versions. Retrain it on your machine with `python train.py` (takes several minutes), then restart the app. |
| Install is very slow or gives odd file errors | The project is inside OneDrive. Pause OneDrive syncing, or move the project to a folder like `C:\projects\`. |

### Re-training
- **Script:** `python train.py` rebuilds `models/rice_yield_model.joblib` and `models/model_meta.json` (fixed random seeds, so the results are reproducible). `python train.py --quick` runs a fast smoke test and writes to `models_quick/` instead.
- **Notebook:** `python -m pip install jupyter matplotlib seaborn statsmodels scipy`, then open `notebooks/rice_yield_ml_pipeline.ipynb`, select the `.venv` kernel, and run all cells top to bottom (~5 min).

## Deploy (Streamlit Community Cloud)
Push this folder to GitHub (do **not** commit `.venv/` or `__pycache__/`) → share.streamlit.io → New app → select repo, main file `app.py`.

## Results (held-out test set, n = 400)
See the "About the model" page or the report. Final model: tuned XGBoost (selected by 5-fold CV).