"""Model training helpers for the ML web app.

Both models are trained on start-up (takes about a second), so no pickled
model files are needed and the app works with any scikit-learn version.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# House prices (regression)
# --------------------------------------------------------------------------
HOUSE_FEATURES = ["Area_sqft", "Bedrooms", "Bathrooms", "Age_years",
                  "Distance_to_city_km", "Garage_spaces", "Location_score"]


def make_house_data(n=1500, seed=RANDOM_STATE):
    """Simulated housing data (same recipe as the notebook in Project 04)."""
    rng = np.random.default_rng(seed)
    area = np.clip(rng.normal(1800, 600, n), 500, 5000).round()
    bedrooms = np.clip((area / 700 + rng.normal(0.8, 0.8, n)).round(), 1, 6).astype(int)
    bathrooms = np.clip((bedrooms * 0.6 + rng.normal(0.5, 0.6, n)).round(), 1, 5).astype(int)
    age = rng.integers(0, 51, n)
    distance = rng.uniform(1, 40, n).round(1)
    garage = rng.integers(0, 3, n)
    location = rng.integers(1, 11, n)

    price = (50000 + 140 * area + 8000 * bedrooms + 15000 * bathrooms - 1200 * age
             - 2500 * distance + 10000 * garage + 12000 * location
             + 0.02 * area * location * 10 + rng.normal(0, 25000, n))

    return pd.DataFrame({"Area_sqft": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
                         "Age_years": age, "Distance_to_city_km": distance,
                         "Garage_spaces": garage, "Location_score": location,
                         "Price": price.round(0)})


def train_house_models():
    data = make_house_data()
    X, y = data[HOUSE_FEATURES], data["Price"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rows.append({"Model": name, "R2": r2_score(y_te, pred),
                     "MAE ($)": mean_absolute_error(y_te, pred)})

    return {
        "models": models,
        "features": HOUSE_FEATURES,
        "metrics": pd.DataFrame(rows).set_index("Model"),
        "importance": pd.Series(models["Decision Tree"].feature_importances_, index=HOUSE_FEATURES),
        "coefficients": pd.Series(models["Linear Regression"].coef_, index=HOUSE_FEATURES),
        "data": data,
    }


# --------------------------------------------------------------------------
# Tumour diagnosis (classification)
# --------------------------------------------------------------------------
CANCER_FEATURES = ["worst radius", "worst texture", "worst concave points",
                   "mean smoothness", "area error", "worst symmetry"]


def train_cancer_models():
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame
    X, y = df[CANCER_FEATURES], df["target"]          # target: 0 = malignant, 1 = benign
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_te, model.predict(X_te)),
                     "ROC-AUC": roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])})

    lr_coef = models["Logistic Regression"].named_steps["logisticregression"].coef_[0]
    ranges = pd.DataFrame({"min": X.min(), "max": X.max(), "median": X.median()})
    presets = {"Typical benign case": X[y == 1].median(), "Typical malignant case": X[y == 0].median()}

    return {
        "models": models,
        "features": CANCER_FEATURES,
        "metrics": pd.DataFrame(rows).set_index("Model"),
        "importance": {
            "Logistic Regression": pd.Series(np.abs(lr_coef), index=CANCER_FEATURES),
            "Decision Tree": pd.Series(models["Decision Tree"].feature_importances_, index=CANCER_FEATURES),
        },
        "ranges": ranges,
        "presets": presets,
    }
