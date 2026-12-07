"""Rice Yield Predictor – Western Visayas (educational, synthetic data)."""
import json, traceback
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap, streamlit as st
from sklearn.pipeline import Pipeline
from features import CAT_COLS, NUM_COLS, RAW_COLS, RANGES  # same code used in training

BASE = Path(__file__).parent
st.set_page_config(page_title="Rice Yield Predictor", page_icon="🌾", layout="centered")

LABELS = {"province": "Province", "season": "Season", "rice_variety": "Rice variety", "irrigation": "Irrigation",
          "farm_area_ha": "Farm area", "rainfall_mm": "Rainfall", "avg_temp_c": "Average temperature",
          "fertilizer_kg_per_ha": "Fertilizer", "soil_ph": "Soil pH", "pest_damage_index": "Pest damage",
          "typhoons_in_season": "Typhoons in season", "farmer_experience_yrs": "Farmer experience",
          "mechanized": "Mechanization"}
ENG_TO_RAW = {"rain_if_rainfed": "irrigation", "temp_dev": "avg_temp_c", "ph_dev": "soil_ph",
              "typhoon_x_pest": "typhoons_in_season", "log_area": "farm_area_ha"}
DISCLAIMER = ("⚠️ **Educational use only.** This model was trained on a *synthetic* dataset created for a course. "
              "Predictions are not real agricultural facts and must not be used for real farming, financial, "
              "insurance or disaster decisions.")


@st.cache_resource
def load():
    model = joblib.load(BASE / "models" / "rice_yield_model.joblib")
    meta = json.load(open(BASE / "models" / "model_meta.json"))
    prep = Pipeline(model.steps[:-1])
    explainer = shap.TreeExplainer(model.named_steps["model"])
    names = [n.split("__", 1)[-1] for n in prep.named_steps["ct"].get_feature_names_out()]
    return model, meta, prep, explainer, names


def explain(prep, explainer, names, row):
    sv = explainer.shap_values(pd.DataFrame(prep.transform(row), columns=names))[0]
    out = {}
    for n, v in zip(names, sv):
        raw = next((c for c in CAT_COLS if n.startswith(c + "_")), None) or ENG_TO_RAW.get(n, n)
        out[raw] = out.get(raw, 0.0) + float(v)
    return pd.Series(out).sort_values(key=abs, ascending=False)


try:
    model, meta, prep, explainer, names = load()
except Exception:
    st.error("The model could not be loaded. Please contact the app maintainers.")
    st.code(traceback.format_exc())
    st.stop()

page = st.sidebar.radio("Menu", ["🌾 Predict yield", "ℹ️ About the model"])
st.sidebar.caption("CS 105 ML Final Project · ISAT-U CCI")

if page.startswith("🌾"):
    st.title("🌾 Rice Yield Predictor")
    st.caption("Western Visayas · estimate rice yield (tons per hectare) for a farm")
    st.warning(DISCLAIMER)
    lv = meta["cat_levels"]
    with st.form("input"):
        c1, c2 = st.columns(2)
        province = c1.selectbox("Province *", lv["province"], index=lv["province"].index("Iloilo"))
        season = c2.selectbox("Season *", lv["season"])
        variety = c1.selectbox("Rice variety *", lv["rice_variety"], index=lv["rice_variety"].index("Inbred"))
        irrigation = c2.selectbox("Irrigation *", lv["irrigation"])
        area = c1.number_input("Farm area (ha) *", *RANGES["farm_area_ha"], 1.4, 0.1)
        rain = c2.number_input("Seasonal rainfall (mm) *", *RANGES["rainfall_mm"], 900.0, 10.0)
        temp = c1.number_input("Average temperature (°C) *", *RANGES["avg_temp_c"], 28.1, 0.1)
        fert = c2.number_input("Fertilizer (kg/ha) *", *RANGES["fertilizer_kg_per_ha"], 90.0, 5.0)
        ph = c1.number_input("Soil pH *", *RANGES["soil_ph"], 6.0, 0.1)
        pest = c2.slider("Pest damage index (0 = none, 1 = severe) *", 0.0, 1.0, 0.22, 0.01)
        typh = c1.number_input("Typhoons in season *", 0, 6, 0, 1)
        exp = c2.number_input("Farmer experience (years) *", 0, 45, 22, 1)
        mech = st.checkbox("Uses mechanization (e.g., tractor/harvester)")
        go = st.form_submit_button("Predict yield", type="primary")

    if go:
        try:
            row = pd.DataFrame([{"province": province, "season": season, "rice_variety": variety, "irrigation": irrigation,
                                 "farm_area_ha": area, "rainfall_mm": rain, "avg_temp_c": temp, "fertilizer_kg_per_ha": fert,
                                 "soil_ph": ph, "pest_damage_index": pest, "typhoons_in_season": typh,
                                 "farmer_experience_yrs": exp, "mechanized": int(mech)}])[RAW_COLS]
            pred = float(np.clip(model.predict(row)[0], 0, None))
            sd = meta["residual_std"]; lo, hi = max(pred - 1.96 * sd, 0), pred + 1.96 * sd
            avg = 3.71
            level = "above" if pred > avg + 0.3 else "below" if pred < avg - 0.3 else "close to"
            st.success(f"### Estimated yield: **{pred:.2f} tons/ha**")
            st.write(f"Typical range (about 95% of similar cases): **{lo:.2f} – {hi:.2f} t/ha**. "
                     f"This is {level} the dataset average of {avg:.2f} t/ha. "
                     f"For a {area:.1f} ha farm, that is roughly **{pred*area:.1f} tons** in total.")
            contrib = explain(prep, explainer, names, row)
            st.subheader("Why this prediction?")
            st.caption("Bars show how much each factor pushed the estimate up (+) or down (−) versus the average farm.")
            top = contrib.head(6)
            st.bar_chart(pd.DataFrame({"Effect on yield (t/ha)": top.rename(index=LABELS)}))
            for k, v in top.head(3).items():
                st.write(f"- **{LABELS[k]}** {'raised' if v > 0 else 'lowered'} the estimate by about **{abs(v):.2f} t/ha**.")
        except Exception:
            st.error("Sorry, something went wrong while making the prediction. Please check your inputs and try again.")
            traceback.print_exc()  # logged on the server only; never shown to the user
    st.caption(DISCLAIMER)

else:
    st.title("ℹ️ About the model")
    st.warning(DISCLAIMER)
    t, b = meta["test_metrics"], meta["baseline_test_metrics"]
    st.markdown(f"""
**Task:** regression – predict rice yield (tons per hectare).  
**Algorithm:** {meta['model_name']} (gradient-boosted decision trees) inside a scikit-learn pipeline
(median imputation → outlier clipping → feature engineering → one-hot encoding). Hyperparameters tuned with
5-fold randomized search; the model was selected by cross-validation on the training set only.  
**Dataset:** `S2_rice_yield_western_visayas.csv` – 2,000 *synthetic* farms, generated by the course instructor
(CS 105, ISAT-U CCI). Train {meta['n_train']} / test {meta['n_test']} (held out).  
**Explanations:** SHAP values (per prediction) and permutation importance (global).
""")
    st.subheader("Test-set performance (never used for training/tuning)")
    st.table(pd.DataFrame({"Final model": t, "Linear baseline (reference)": b}).T.round(3)
             .rename(columns={"MAPE_%": "MAPE (%)"}))
    st.caption("Honest note: the linear baseline is only slightly worse, because the synthetic data are mostly additive.")
    st.subheader("Cross-validation comparison")
    st.dataframe(pd.DataFrame(meta["cv_table"]).set_index("Model").round(3))
    st.subheader("Most important factors")
    fi = pd.Series(meta["feature_importance"]).head(8)
    st.bar_chart(pd.DataFrame({"Importance (RMSE increase)": fi.rename(index=LABELS)}))
    for f, cap in [("fig8_pred_vs_actual.png", "Predicted vs actual (test set)"), ("fig10_shap.png", "SHAP summary")]:
        if (BASE / "figures" / f).exists():
            st.image(str(BASE / "figures" / f), caption=cap)
    st.subheader("Ethics & privacy")
    st.write("No personal data are used (Data Privacy Act of 2012, RA 10173). Possible risks: bias toward groups that are "
             "rare in the data and misuse of estimates for credit, insurance or aid decisions. Use only for learning.")
