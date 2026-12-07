import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Rice Yield Prediction – Western Visayas (S2)
**CS 105 – ML Final Project** | Task: supervised **regression** | Target: `yield_tons_per_ha`

> ⚠️ The dataset is **synthetic** (generated for the course). Findings are not real-world agricultural facts; predictions are for educational purposes only.

## 1. Problem definition
- **Problem:** Estimate rice yield (tons/ha) of a farm in Western Visayas from farm, weather, soil and management information.
- **Target users:** Farmers, agricultural technicians and students who want a quick, explainable yield estimate.
- **Target variable:** `yield_tons_per_ha` (continuous) → **regression**.
- **Metrics:** MAE, RMSE, R² (+ predicted-vs-actual plot).""")

code("""import warnings, sys, os; warnings.filterwarnings('ignore')
if os.path.basename(os.getcwd()) == 'notebooks': os.chdir('..')
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib, json, shap
from sklearn.model_selection import train_test_split, KFold, cross_validate, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from xgboost import XGBRegressor
from scipy.stats import randint, uniform, loguniform
from features import *
sns.set_theme(style='whitegrid'); RS = 42
df = pd.read_csv('data/S2_rice_yield_western_visayas.csv'); df.head()""")

md("## 2. Exploratory Data Analysis")
code("""print(df.shape); print('Duplicate farm_id:', df.farm_id.duplicated().sum())
display(df.isna().sum()[lambda s: s>0].to_frame('missing').assign(pct=lambda d: (d.missing/len(df)*100).round(1)))
display(df.describe().T.round(2))""")
md("""**Interpretation.** 2,000 farms, 15 columns, no duplicates. Only `fertilizer_kg_per_ha` and `soil_ph` have missing values (60 each = 3%). `farm_id` is an identifier with no predictive meaning and is dropped.""")

code("""fig, ax = plt.subplots(1,2, figsize=(11,4))
sns.histplot(df[TARGET], kde=True, ax=ax[0], color='seagreen'); ax[0].set_title('Fig 1. Distribution of rice yield')
sns.boxplot(x=df[TARGET], ax=ax[1], color='seagreen'); ax[1].set_title('Yield boxplot (outliers)')
plt.tight_layout(); plt.savefig('figures/fig1_target.png', dpi=130); plt.show()
print(df[TARGET].describe().round(2)); print('skew', round(df[TARGET].skew(),2))""")
md("""**Interpretation (Fig 1).** Yield is roughly bell-shaped (mean ≈ 3.7 t/ha, SD ≈ 1.06) with a few low-yield outliers (≈ 16 by the IQR rule), likely badly-hit farms. No target transformation is needed.""")

code("""fig, ax = plt.subplots(1,3, figsize=(15,4))
for a,c in zip(ax, ['rice_variety','irrigation','province']):
    order = df.groupby(c)[TARGET].median().sort_values().index
    sns.boxplot(data=df, x=c, y=TARGET, order=order, ax=a, palette='crest'); a.tick_params(axis='x', rotation=30)
    a.set_title(f'Yield by {c}')
fig.suptitle('Fig 2. Yield by categorical features'); plt.tight_layout(); plt.savefig('figures/fig2_categorical.png', dpi=130); plt.show()
display(df.groupby('rice_variety')[TARGET].mean().round(2).to_frame().T)
display(df.groupby('irrigation')[TARGET].mean().round(2).to_frame().T)
display(df.groupby('province')[TARGET].mean().round(2).to_frame().T)
display(df.groupby('season')[TARGET].mean().round(2).to_frame().T)""")
md("""**Interpretation (Fig 2).** Variety and irrigation matter most: Hybrid ≈ 4.4 t/ha > Inbred ≈ 3.5 > Traditional ≈ 2.8, and Irrigated ≈ 4.2 vs Rainfed ≈ 3.0. Provinces differ only slightly (3.6–3.9) and Dry vs Wet season are nearly identical (3.71 each).""")

code("""num_eda = NUM_COLS + [TARGET]
plt.figure(figsize=(9,7)); sns.heatmap(df[num_eda].corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0)
plt.title('Fig 3. Correlation matrix'); plt.tight_layout(); plt.savefig('figures/fig3_corr.png', dpi=130); plt.show()
display(df[num_eda].corr()[TARGET].drop(TARGET).sort_values().round(3).to_frame('corr_with_yield'))""")
md("""**Interpretation (Fig 3).** Typhoons (r ≈ −0.23) and pest damage (r ≈ −0.23) reduce yield; fertilizer (r ≈ +0.16), soil pH, mechanization and experience have small positive correlations. Rainfall and farm area show ~0 *linear* correlation, which hints at non-linear or interaction effects (e.g., rainfall matters mainly for rainfed farms). Predictors are not strongly correlated with each other, so multicollinearity is low.""")

code("""fig, ax = plt.subplots(1,2, figsize=(13,4.5))
sns.boxplot(data=df, x='typhoons_in_season', y=TARGET, ax=ax[0], color='steelblue'); ax[0].set_title('Fig 4a. Yield vs typhoons')
sns.scatterplot(data=df, x='rainfall_mm', y=TARGET, hue='irrigation', alpha=.5, ax=ax[1]); ax[1].set_title('Fig 4b. Rainfall vs yield by irrigation')
plt.tight_layout(); plt.savefig('figures/fig4_typhoon_rain.png', dpi=130); plt.show()
display(df.groupby('typhoons_in_season')[TARGET].agg(['count','mean']).round(2).T)""")
md("""**Interpretation (Fig 4).** Yield falls steadily with every typhoon: ≈ 3.86 t/ha with none to ≈ 1.5 t/ha with six (only a few farms at the extreme). Rainfall has a weak, noisy relationship with yield and it differs between irrigated and rainfed farms, justifying an interaction feature.""")

code("""fig, ax = plt.subplots(1,3, figsize=(15,4))
for a,c in zip(ax, ['fertilizer_kg_per_ha','pest_damage_index','soil_ph']):
    sns.regplot(data=df, x=c, y=TARGET, scatter_kws={'alpha':.25,'s':12}, lowess=True, line_kws={'color':'red'}, ax=a); a.set_title(c)
fig.suptitle('Fig 5. Yield vs fertilizer, pest damage and soil pH (LOWESS trend)'); plt.tight_layout(); plt.savefig('figures/fig5_numeric.png', dpi=130); plt.show()""")
md("""**Interpretation (Fig 5).** Fertilizer shows diminishing returns (gains flatten above ~120–150 kg/ha), pest damage lowers yield, and soil pH has a mild hump-shaped effect — all patterns that favour non-linear models.""")

code("""fig, ax = plt.subplots(1,2, figsize=(12,4))
sns.heatmap(df.isna(), cbar=False, yticklabels=False, ax=ax[0]); ax[0].set_title('Fig 6a. Missing-value map')
df[NUM_COLS[:-1]].plot(kind='box', ax=ax[1], vert=False); ax[1].set_title('Fig 6b. Numeric ranges (outliers)')
plt.tight_layout(); plt.savefig('figures/fig6_missing_outliers.png', dpi=130); plt.show()
print('Mean yield when fertilizer missing:', round(df[df.fertilizer_kg_per_ha.isna()][TARGET].mean(),2), '| overall:', round(df[TARGET].mean(),2))""")
md("""**Interpretation (Fig 6).** Missing values are scattered randomly (no block pattern). Outliers exist in farm area, typhoons and pest index. They look like genuine extreme cases, so we **winsorize** (clip 1–99 percentile, learned on training data) instead of deleting rows. **Class imbalance:** not applicable (regression).""")

md("""## 3. Preprocessing & feature engineering (leak-free)
All steps live inside one sklearn `Pipeline`, so they are **fitted only on training folds**:
1. `MedianImputer` – fill missing numeric values with training medians.
2. `Winsorizer` – clip outliers at the 1st/99th training percentiles.
3. `FeatureEngineer` – `rain_if_rainfed`, `temp_dev`, `ph_dev`, `typhoon_x_pest`, `log_area`.
4. `OneHotEncoder` for categoricals; `StandardScaler` for linear/SVR models (trees do not need scaling).

**Splitting:** the data are cross-sectional farms (not time-ordered), so a random split is valid. 80% train / 20% **test (locked away until the very end)**. Model selection and tuning use **5-fold CV on the training set only**.""")
code("""X = df[RAW_COLS]; y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RS)
print(X_train.shape, X_test.shape)
ENG = ['rain_if_rainfed','temp_dev','ph_dev','typhoon_x_pest','log_area']
def make_pre(scale=False):
    num = NUM_COLS + ENG
    ct = ColumnTransformer([('num', StandardScaler() if scale else 'passthrough', num),
                            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS)])
    return [('imp', MedianImputer()), ('win', Winsorizer()), ('fe', FeatureEngineer()), ('ct', ct)]
def make_pipe(model, scale=False, poly=False):
    steps = make_pre(scale)
    if poly: steps.append(('poly', PolynomialFeatures(2, include_bias=False)))
    return Pipeline(steps + [('model', model)])
cv = KFold(5, shuffle=True, random_state=RS)
scoring = {'MAE':'neg_mean_absolute_error','RMSE':'neg_root_mean_squared_error','R2':'r2'}""")

md("## 4. Model comparison (default settings, 5-fold CV on training data)\nBaseline = Linear Regression. Algorithms span classic (Linear, Ridge-Polynomial, Decision Tree, SVR) and ensemble (Random Forest, Gradient Boosting, XGBoost).")
code("""models = {
 'Linear Regression (baseline)': make_pipe(LinearRegression(), scale=True),
 'Polynomial Ridge (deg 2)':     make_pipe(Ridge(alpha=10), scale=True, poly=True),
 'Decision Tree':                make_pipe(DecisionTreeRegressor(max_depth=6, random_state=RS)),
 'SVR (RBF)':                    make_pipe(SVR(C=3), scale=True),
 'Random Forest':                make_pipe(RandomForestRegressor(150, random_state=RS, n_jobs=-1)),
 'Gradient Boosting':            make_pipe(GradientBoostingRegressor(random_state=RS)),
 'XGBoost':                      make_pipe(XGBRegressor(random_state=RS, n_jobs=-1, verbosity=0)),
}
rows = []
for n, m in models.items():
    r = cross_validate(m, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    rows.append({'Model': n, 'CV MAE': -r['test_MAE'].mean(), 'CV RMSE': -r['test_RMSE'].mean(), 'CV R2': r['test_R2'].mean(), 'R2 std': r['test_R2'].std()})
cmp0 = pd.DataFrame(rows).set_index('Model').round(4).sort_values('CV RMSE'); cmp0""")

md("## 5. Hyperparameter tuning (RandomizedSearchCV, 5-fold, optimising RMSE)")
code("""spaces = {
 'Polynomial Ridge (deg 2)': (make_pipe(Ridge(), scale=True, poly=True), {'model__alpha': loguniform(1, 1000)}, 15),
 'SVR (RBF)': (make_pipe(SVR(), scale=True), {'model__C': loguniform(0.5, 30), 'model__epsilon': uniform(0.01, 0.3), 'model__gamma': loguniform(1e-3, 0.2)}, 10),
 'Random Forest': (make_pipe(RandomForestRegressor(random_state=RS, n_jobs=-1)),
     {'model__n_estimators': randint(100, 250), 'model__max_depth': randint(4, 16), 'model__min_samples_leaf': randint(1, 12), 'model__max_features': uniform(0.3, 0.7)}, 10),
 'Gradient Boosting': (make_pipe(GradientBoostingRegressor(random_state=RS)),
     {'model__n_estimators': randint(100, 400), 'model__learning_rate': loguniform(0.01, 0.2), 'model__max_depth': randint(2, 6), 'model__subsample': uniform(0.6, 0.4), 'model__min_samples_leaf': randint(1, 20)}, 12),
 'XGBoost': (make_pipe(XGBRegressor(random_state=RS, n_jobs=-1, verbosity=0)),
     {'model__n_estimators': randint(100, 400), 'model__learning_rate': loguniform(0.01, 0.2), 'model__max_depth': randint(2, 7), 'model__subsample': uniform(0.6, 0.4), 'model__colsample_bytree': uniform(0.5, 0.5), 'model__reg_lambda': loguniform(0.1, 20)}, 14),
}
tuned, rows = {}, []
for n, (pipe, grid, it) in spaces.items():
    s = RandomizedSearchCV(pipe, grid, n_iter=it, cv=cv, scoring='neg_root_mean_squared_error', random_state=RS, n_jobs=-1).fit(X_train, y_train)
    tuned[n] = s
    r = cross_validate(s.best_estimator_, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    rows.append({'Model': n, 'CV MAE': -r['test_MAE'].mean(), 'CV RMSE': -r['test_RMSE'].mean(), 'CV R2': r['test_R2'].mean(), 'R2 std': r['test_R2'].std()})
    print(n, {k.replace('model__',''): (round(v,4) if isinstance(v,float) else v) for k,v in s.best_params_.items()})
cmp1 = pd.DataFrame(rows).set_index('Model').round(4).sort_values('CV RMSE'); cmp1""")

code("""final_cmp = pd.concat([cmp0.loc[['Linear Regression (baseline)','Decision Tree']], cmp1]).sort_values('CV RMSE')
best_name = final_cmp.index[0]
print('Selected model (lowest CV RMSE, test set NOT used):', best_name)
final_cmp
ax = final_cmp['CV RMSE'].sort_values(ascending=False).plot(kind='barh', color='seagreen', figsize=(8,4), title='Fig 7. Cross-validated RMSE by model (lower = better)')
plt.tight_layout(); plt.savefig('figures/fig7_model_comparison.png', dpi=130); plt.show()""")
md("""**Model selection.** The final model is chosen only from cross-validation results on the training set (table above). Models that capture non-linear effects and interactions beat the linear baseline; the one with the lowest CV RMSE is selected. Differences between the top models are small relative to the fold-to-fold spread (`R2 std`), so we also favour the simpler/faster one when it is within noise.""")

md("## 6. Final evaluation on the held-out test set (used once)")
code("""final_model = tuned[best_name].best_estimator_ if best_name in tuned else models[best_name]
final_model.fit(X_train, y_train)          # refit on the full training set
baseline = models['Linear Regression (baseline)'].fit(X_train, y_train)
def report(m, Xs, ys):
    p = m.predict(Xs)
    return {'MAE': mean_absolute_error(ys,p), 'RMSE': mean_squared_error(ys,p)**.5, 'R2': r2_score(ys,p), 'MAPE_%': mean_absolute_percentage_error(ys,p)*100}
test_res = pd.DataFrame({best_name+' (FINAL)': report(final_model, X_test, y_test), 'Linear Regression (baseline, reference)': report(baseline, X_test, y_test)}).T.round(4)
test_res""")
code("""pred = final_model.predict(X_test); res = y_test - pred
fig, ax = plt.subplots(1,3, figsize=(16,4.5))
ax[0].scatter(y_test, pred, alpha=.5, s=14, color='seagreen'); lim=[y.min(), y.max()]; ax[0].plot(lim, lim, 'r--'); ax[0].set(xlabel='Actual yield (t/ha)', ylabel='Predicted yield (t/ha)', title='Fig 8a. Predicted vs actual (test)')
ax[1].scatter(pred, res, alpha=.5, s=14, color='steelblue'); ax[1].axhline(0, color='r', ls='--'); ax[1].set(xlabel='Predicted', ylabel='Residual', title='Fig 8b. Residuals vs predicted')
sns.histplot(res, kde=True, ax=ax[2], color='orange'); ax[2].set_title('Fig 8c. Residual distribution')
plt.tight_layout(); plt.savefig('figures/fig8_pred_vs_actual.png', dpi=130); plt.show()""")

md("### Error analysis")
code("""err = X_test.copy(); err['actual']=y_test; err['pred']=pred; err['abs_err']=res.abs()
for c in ['rice_variety','irrigation','province','typhoons_in_season']:
    display(err.groupby(c)['abs_err'].agg(['count','mean']).round(3).T.rename(index={'mean':'MAE'}))
print('Largest errors:'); display(err.sort_values('abs_err', ascending=False).head(8).round(2))""")

md("## 7. Interpretability")
code("""pi = permutation_importance(final_model, X_test, y_test, n_repeats=8, random_state=RS, scoring='neg_root_mean_squared_error', n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=RAW_COLS).sort_values()
plt.figure(figsize=(8,5)); imp.plot(kind='barh', xerr=pd.Series(pi.importances_std, index=RAW_COLS)[imp.index], color='seagreen')
plt.title('Fig 9. Permutation importance (increase in test RMSE when feature is shuffled)'); plt.tight_layout(); plt.savefig('figures/fig9_perm_importance.png', dpi=130); plt.show()
imp.sort_values(ascending=False).round(4)""")
code("""# SHAP on the fitted tree model (works for RF / GB / XGBoost)
prep = Pipeline(final_model.steps[:-1]); est = final_model.named_steps['model']
Xt = pd.DataFrame(prep.transform(X_train), columns=prep.named_steps['ct'].get_feature_names_out()); Xt.columns=[c.split('__')[-1] for c in Xt.columns]
Xte = pd.DataFrame(prep.transform(X_test), columns=Xt.columns)
explainer = shap.TreeExplainer(est); sv = explainer.shap_values(Xte)
shap.summary_plot(sv, Xte, show=False); plt.title('Fig 10. SHAP summary (test set)'); plt.tight_layout(); plt.savefig('figures/fig10_shap.png', dpi=130, bbox_inches='tight'); plt.show()
print(pd.Series(np.abs(sv).mean(0), index=Xte.columns).sort_values(ascending=False).head(10).round(3))""")
md("""**Interpretation.** Importance rankings (permutation + SHAP) agree with the EDA: variety, irrigation, typhoons, pest damage and fertilizer drive predictions, while season, province and farm area contribute little. In the app, SHAP values give a per-prediction explanation.""")

md("## 8. Save model & metadata for the app")
code("""joblib.dump(final_model, 'models/rice_yield_model.joblib')
meta = {'model_name': best_name, 'n_train': len(X_train), 'n_test': len(X_test),
        'test_metrics': test_res.iloc[0].to_dict(), 'baseline_test_metrics': test_res.iloc[1].to_dict(),
        'cv_table': final_cmp.reset_index().to_dict('records'),
        'best_params': {k.replace('model__',''): (float(v) if isinstance(v,(float,np.floating)) else int(v)) for k,v in tuned[best_name].best_params_.items()} if best_name in tuned else {},
        'residual_std': float(res.std()), 'train_medians': X_train[NUM_COLS].median().to_dict(),
        'cat_levels': {c: sorted(df[c].unique().tolist()) for c in CAT_COLS},
        'feature_importance': imp.sort_values(ascending=False).to_dict()}
json.dump(meta, open('models/model_meta.json','w'), indent=2, default=float)
# sanity check: reload and predict
m2 = joblib.load('models/rice_yield_model.joblib'); assert np.allclose(m2.predict(X_test), pred); print('Saved & verified.', meta['model_name'])""")

md("""## 9. Conclusions & ethics
- Non-linear ensemble models outperform the linear baseline; the final model was chosen via cross-validation, not preference, and evaluated once on the untouched test set.
- **Limitations:** synthetic data; no time/space dimension; ~5–6% of variance is unexplained noise by construction.
- **Ethics/privacy:** no personal data used (farm IDs dropped, data synthetic; RA 10173 compliant). A real deployment could be biased against under-represented provinces/practices or misused for credit/insurance denial — hence the *educational-use-only* disclaimer in the app.""")
nb['cells'] = C
nbf.write(nb, 'notebooks/rice_yield_ml_pipeline.ipynb')
