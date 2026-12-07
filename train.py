"""Part 2 of 3: model training, tuning, evaluation and saving.
Usage:  python train.py          (full run, ~5 min, overwrites models/)
        python train.py --quick  (smoke test, writes to models_quick/)"""
import sys, json, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import randint, uniform, loguniform
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from features import CAT_COLS, NUM_COLS, RAW_COLS, TARGET, make_pipe

warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv
OUT = Path("models_quick" if QUICK else "models"); OUT.mkdir(exist_ok=True)
RS = 42
it = lambda n: 2 if QUICK else n

df = pd.read_csv("data/S2_rice_yield_western_visayas.csv")
X, y = df[RAW_COLS], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RS)
cv = KFold(5, shuffle=True, random_state=RS)
scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

def cv_row(name, model):
    r = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    return {"Model": name, "CV MAE": -r["test_MAE"].mean(), "CV RMSE": -r["test_RMSE"].mean(),
            "CV R2": r["test_R2"].mean(), "R2 std": r["test_R2"].std()}

# 1) baseline + default models
baseline = make_pipe(LinearRegression(), scale=True)
tree = make_pipe(DecisionTreeRegressor(max_depth=6, random_state=RS))
rows = [cv_row("Linear Regression (baseline)", baseline), cv_row("Decision Tree", tree)]

# 2) tuned models (RandomizedSearchCV, 5-fold, RMSE)
spaces = {
 "Polynomial Ridge (deg 2)": (make_pipe(Ridge(), scale=True, poly=True), {"model__alpha": loguniform(1, 1000)}, 15),
 "SVR (RBF)": (make_pipe(SVR(), scale=True), {"model__C": loguniform(0.5, 30), "model__epsilon": uniform(0.01, 0.3), "model__gamma": loguniform(1e-3, 0.2)}, 10),
 "Random Forest": (make_pipe(RandomForestRegressor(random_state=RS, n_jobs=-1)),
     {"model__n_estimators": randint(100, 250), "model__max_depth": randint(4, 16), "model__min_samples_leaf": randint(1, 12), "model__max_features": uniform(0.3, 0.7)}, 10),
 "Gradient Boosting": (make_pipe(GradientBoostingRegressor(random_state=RS)),
     {"model__n_estimators": randint(100, 400), "model__learning_rate": loguniform(0.01, 0.2), "model__max_depth": randint(2, 6), "model__subsample": uniform(0.6, 0.4), "model__min_samples_leaf": randint(1, 20)}, 12),
 "XGBoost": (make_pipe(XGBRegressor(random_state=RS, n_jobs=-1, verbosity=0)),
     {"model__n_estimators": randint(100, 400), "model__learning_rate": loguniform(0.01, 0.2), "model__max_depth": randint(2, 7), "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5), "model__reg_lambda": loguniform(0.1, 20)}, 14),
}
tuned = {}
for name, (pipe, grid, n) in spaces.items():
    s = RandomizedSearchCV(pipe, grid, n_iter=it(n), cv=cv, scoring="neg_root_mean_squared_error", random_state=RS, n_jobs=-1).fit(X_train, y_train)
    tuned[name] = s; rows.append(cv_row(name, s.best_estimator_)); print("tuned", name)

cmp = pd.DataFrame(rows).set_index("Model").sort_values("CV RMSE"); print(cmp.round(4))
best = cmp.index[0]                       # selection uses CV only (test set untouched)
final = tuned[best].best_estimator_ if best in tuned else (baseline if best.startswith("Linear") else tree)
final.fit(X_train, y_train); baseline.fit(X_train, y_train)

# 3) one-time evaluation on the held-out test set
def report(m):
    p = m.predict(X_test)
    return {"MAE": mean_absolute_error(y_test, p), "RMSE": mean_squared_error(y_test, p) ** .5,
            "R2": r2_score(y_test, p), "MAPE_%": mean_absolute_percentage_error(y_test, p) * 100}
test_m, base_m = report(final), report(baseline); print(best, test_m, "\nbaseline", base_m)

pi = permutation_importance(final, X_test, y_test, n_repeats=8, random_state=RS, scoring="neg_root_mean_squared_error", n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=RAW_COLS).sort_values(ascending=False)

# 4) save pipeline + metadata used by app.py
joblib.dump(final, OUT / "rice_yield_model.joblib")
meta = {"model_name": best, "n_train": len(X_train), "n_test": len(X_test), "test_metrics": test_m, "baseline_test_metrics": base_m,
        "cv_table": cmp.reset_index().to_dict("records"),
        "best_params": {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in tuned[best].best_params_.items()} if best in tuned else {},
        "residual_std": float((y_test - final.predict(X_test)).std()), "train_medians": X_train[NUM_COLS].median().to_dict(),
        "cat_levels": {c: sorted(df[c].unique().tolist()) for c in CAT_COLS}, "feature_importance": imp.to_dict()}
json.dump(meta, open(OUT / "model_meta.json", "w"), indent=2, default=float)
print("saved to", OUT)
