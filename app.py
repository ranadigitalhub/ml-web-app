"""Interactive ML web app (Streamlit).

Run locally:   streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

from model_utils import train_cancer_models, train_house_models

st.set_page_config(page_title="Interactive ML App", page_icon="🤖", layout="wide")


# --------------------------------------------------------------------------
# Cached model loading (models are trained once per server start)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training models...")
def load_house():
    return train_house_models()


@st.cache_resource(show_spinner="Training models...")
def load_cancer():
    return train_cancer_models()


def init_state(key, value):
    """Give a slider its start value once, so presets can change it later."""
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------------------------------
# Page 1 - House price regression
# --------------------------------------------------------------------------
HOUSE_PRESETS = {
    "Starter home": dict(Area_sqft=900, Bedrooms=2, Bathrooms=1, Age_years=30,
                         Distance_to_city_km=25.0, Garage_spaces=0, Location_score=4),
    "Family home": dict(Area_sqft=2200, Bedrooms=3, Bathrooms=2, Age_years=10,
                        Distance_to_city_km=8.0, Garage_spaces=2, Location_score=8),
    "Luxury house": dict(Area_sqft=4200, Bedrooms=5, Bathrooms=4, Age_years=2,
                         Distance_to_city_km=3.0, Garage_spaces=2, Location_score=10),
}


def load_house_preset(name):
    for feature, value in HOUSE_PRESETS[name].items():
        st.session_state["house_" + feature] = value


def house_page():
    bundle = load_house()
    models, features = bundle["models"], bundle["features"]

    st.header("🏠 House Price Predictor")
    st.write("Move the sliders and the predicted price updates instantly. "
             "Two models are compared: **Linear Regression** and a **Decision Tree**.")

    for feature, value in HOUSE_PRESETS["Family home"].items():
        init_state("house_" + feature, value)

    st.write("**Quick presets**")
    preset_cols = st.columns(len(HOUSE_PRESETS))
    for col, name in zip(preset_cols, HOUSE_PRESETS):
        col.button(name, on_click=load_house_preset, args=(name,), key="btn_" + name)

    left, right = st.columns([1, 1.4])

    with left:
        st.subheader("House details")
        values = {
            "Area_sqft": st.slider("Area (sq ft)", 500, 5000, step=50, key="house_Area_sqft"),
            "Bedrooms": st.slider("Bedrooms", 1, 6, key="house_Bedrooms"),
            "Bathrooms": st.slider("Bathrooms", 1, 5, key="house_Bathrooms"),
            "Age_years": st.slider("Age of house (years)", 0, 50, key="house_Age_years"),
            "Distance_to_city_km": st.slider("Distance to city centre (km)", 1.0, 40.0, step=0.5,
                                             key="house_Distance_to_city_km"),
            "Garage_spaces": st.slider("Garage spaces", 0, 2, key="house_Garage_spaces"),
            "Location_score": st.slider("Location score (1 = poor, 10 = excellent)", 1, 10,
                                        key="house_Location_score"),
        }

    X_new = pd.DataFrame([values], columns=features)
    predictions = {name: float(model.predict(X_new)[0]) for name, model in models.items()}

    with right:
        st.subheader("Predicted price")
        c1, c2 = st.columns(2)
        c1.metric("Linear Regression", f"${predictions['Linear Regression']:,.0f}")
        c2.metric("Decision Tree", f"${predictions['Decision Tree']:,.0f}",
                  delta=f"{predictions['Decision Tree'] - predictions['Linear Regression']:,.0f} vs linear")

        st.caption("A Decision Tree predicts in steps and cannot go beyond the prices it saw in training, "
                   "so it can differ a lot from the smooth Linear Regression for very small or very large houses.")

        avg = np.mean(list(predictions.values()))
        st.info(f"Average of both models: **${avg:,.0f}**")

        st.markdown("**How does the price change with area?** (all other inputs stay as set)")
        sweep_area = np.arange(500, 5001, 100)
        sweep = pd.DataFrame({"Area_sqft": sweep_area})
        for name, model in models.items():
            grid = pd.DataFrame([values] * len(sweep_area), columns=features)
            grid["Area_sqft"] = sweep_area
            sweep[name] = model.predict(grid)
        st.line_chart(sweep.set_index("Area_sqft"))

    st.markdown("---")
    with st.expander("How good are these models? (test set results)"):
        st.dataframe(bundle["metrics"].style.format({"R2": "{:.3f}", "MAE ($)": "${:,.0f}"}))
        st.caption("R2 closer to 1 is better. MAE is the average error in dollars.")

    with st.expander("What matters most for the price?"):
        t1, t2 = st.tabs(["Linear Regression (price change per +1 unit)", "Decision Tree (importance)"])
        with t1:
            st.bar_chart(bundle["coefficients"])
        with t2:
            st.bar_chart(bundle["importance"])

    st.caption("Data is simulated (1,500 houses) for learning purposes. Predictions are not real valuations.")


# --------------------------------------------------------------------------
# Page 2 - Tumour classification
# --------------------------------------------------------------------------
def load_cancer_preset(name):
    bundle = load_cancer()
    for feature in bundle["features"]:
        st.session_state["cancer_" + feature] = float(bundle["presets"][name][feature])


def cancer_page():
    bundle = load_cancer()
    features, ranges = bundle["features"], bundle["ranges"]

    st.header("🩺 Tumour Diagnosis Classifier")
    st.warning("Learning project only. This is **not** a medical tool and must never be used for real diagnosis.")
    st.write("Set the cell-nucleus measurements and see the predicted class and probability in real time "
             "(trained on the Breast Cancer Wisconsin dataset, 569 patients).")

    model_name = st.radio("Model", list(bundle["models"]), horizontal=True)
    model = bundle["models"][model_name]

    for feature in features:
        init_state("cancer_" + feature, float(ranges.loc[feature, "median"]))

    st.write("**Quick presets** (median values of each class in the dataset)")
    preset_cols = st.columns(len(bundle["presets"]))
    for col, name in zip(preset_cols, bundle["presets"]):
        col.button(name, on_click=load_cancer_preset, args=(name,), key="btn_" + name)

    left, right = st.columns([1, 1.2])

    with left:
        st.subheader("Measurements")
        values = {}
        for feature in features:
            lo, hi = float(ranges.loc[feature, "min"]), float(ranges.loc[feature, "max"])
            step = float(max((hi - lo) / 200, 0.0001))
            values[feature] = st.slider(feature.capitalize(), lo, hi, step=step, key="cancer_" + feature)

    X_new = pd.DataFrame([values], columns=features)
    proba = model.predict_proba(X_new)[0]            # classes are [0 = malignant, 1 = benign]
    p_malignant, p_benign = float(proba[0]), float(proba[1])

    with right:
        st.subheader("Prediction")
        if p_benign >= 0.5:
            st.success(f"Predicted class: **Benign** ({p_benign * 100:.1f}% probability)")
        else:
            st.error(f"Predicted class: **Malignant** ({p_malignant * 100:.1f}% probability)")

        c1, c2 = st.columns(2)
        c1.metric("Benign probability", f"{p_benign * 100:.1f}%")
        c2.metric("Malignant probability", f"{p_malignant * 100:.1f}%")

        st.write("Malignant risk")
        st.progress(int(round(p_malignant * 100)))
        st.bar_chart(pd.DataFrame({"Probability": [p_malignant, p_benign]}, index=["Malignant", "Benign"]))

    st.markdown("---")
    with st.expander("How good is this model? (test set results)"):
        st.dataframe(bundle["metrics"].style.format("{:.3f}"))

    with st.expander("Which measurements matter most?"):
        st.bar_chart(bundle["importance"][model_name])
        st.caption("Logistic Regression: absolute size of the scaled coefficients. "
                   "Decision Tree: feature importance.")


# --------------------------------------------------------------------------
# Page 3 - About
# --------------------------------------------------------------------------
def about_page():
    st.header("ℹ️ About this app")
    st.markdown(
        """
This app turns two trained **Scikit-learn** models into an interactive web app built with **Streamlit**.

**How it works**
1. When the app starts, the models are trained once and cached.
2. Every slider change re-runs the script and sends the new inputs to the model.
3. The prediction is shown instantly, together with charts that explain it.

**Models**
| App page | Task | Models | Data |
|---|---|---|---|
| House Price Predictor | Regression | Linear Regression, Decision Tree | Simulated, 1,500 houses |
| Tumour Diagnosis | Classification | Logistic Regression, Decision Tree | Breast Cancer Wisconsin (real) |

**Tech stack:** Python, Streamlit, Scikit-learn, Pandas, NumPy

**Author:** Rana Ranjeet Kumar Chaurasiya
        """
    )


# --------------------------------------------------------------------------
def main():
    st.sidebar.title("🤖 Interactive ML App")
    page = st.sidebar.radio("Choose a model", ["House Price Predictor", "Tumour Diagnosis", "About"])
    st.sidebar.caption("Built with Streamlit and Scikit-learn")

    if page == "House Price Predictor":
        house_page()
    elif page == "Tumour Diagnosis":
        cancer_page()
    else:
        about_page()


main()
