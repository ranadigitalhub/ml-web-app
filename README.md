# Interactive ML Web App (Streamlit)

A web app that turns trained **Scikit-learn** models into an interactive tool. Move the sliders and the prediction updates in real time.

**Live demo:** _add your Streamlit link here after deploying_

## Features
- **House Price Predictor (regression):** 7 sliders (area, bedrooms, bathrooms, age, distance to city, garage, location score). Compares **Linear Regression** and a **Decision Tree**, shows how the price changes with area, and explains which features matter most.
- **Tumour Diagnosis Classifier (classification):** 6 measurement sliders. Choose **Logistic Regression** or **Decision Tree**, see the predicted class, the probability of each class, a risk bar and feature importance.
- **Quick presets** (for example "Luxury house" or "Typical malignant case") fill all sliders in one click.
- **Model quality** (R2, MAE, accuracy, ROC-AUC) is shown inside the app.

## How it works
1. `model_utils.py` creates the data and trains the models. They are trained once when the app starts and cached with `st.cache_resource`, so no model files are needed.
2. `app.py` builds the interface. Every slider change re-runs the script and sends the new values to `model.predict()`.

| Page | Task | Models | Data |
|------|------|--------|------|
| House Price Predictor | Regression | Linear Regression, Decision Tree | Simulated, 1,500 houses |
| Tumour Diagnosis | Classification | Logistic Regression, Decision Tree | Breast Cancer Wisconsin (569 real patients) |

## Model results (test set)
| Model | Metric |
|-------|--------|
| House price - Linear Regression | R2 = 0.958, MAE about $19,134 |
| House price - Decision Tree | R2 = 0.869, MAE about $33,761 |
| Tumour - Logistic Regression | Accuracy = 97.4%, ROC-AUC = 0.994 |
| Tumour - Decision Tree | Accuracy = 95.6%, ROC-AUC = 0.964 |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy for free (Streamlit Community Cloud)
1. Upload this project to a public GitHub repository.
2. Go to **share.streamlit.io** and sign in with GitHub.
3. Click **Create app**, choose the repository, branch `main` and main file `app.py`.
4. Click **Deploy**. Your app gets a public link like `https://your-app.streamlit.app`.

## Project structure
```
app.py            Streamlit interface (pages, sliders, charts)
model_utils.py    Data creation and model training
requirements.txt  Python packages
README.md         This file
```

## Tech stack
Python, Streamlit, Scikit-learn, Pandas, NumPy

## Limitations
- House data is simulated, so prices are not real valuations.
- The tumour classifier is a learning project and **must not be used for real medical decisions**.
- The tumour models use only 6 of the 30 available measurements to keep the sliders simple.

## Author
Rana Ranjeet Kumar Chaurasiya
