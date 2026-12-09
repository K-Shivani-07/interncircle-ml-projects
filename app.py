import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="House Price Predictor | InternCircle Project 05",
    page_icon="🏠",
    layout="wide",
)

MODEL_DIR = Path(__file__).parent / "model"
WEIGHTS_PATH = MODEL_DIR / "model_weights.json"
PKL_PATH = MODEL_DIR / "house_price_model.pkl"


@st.cache_resource
def load_model_artifacts():
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
        weights = json.load(f)

    sklearn_model = None
    backend = "Portable NumPy Weights (model_weights.json)"
    if PKL_PATH.exists():
        try:
            import sklearn  # noqa: F401
            with open(PKL_PATH, "rb") as f:
                sklearn_model = pickle.load(f)
            backend = "Scikit-Learn Pipeline (house_price_model.pkl)"
        except Exception:
            sklearn_model = None

    return weights, sklearn_model, backend


def predict_price(features_dict: dict, weights: dict, sklearn_model=None):
    cols = weights["feature_cols"]
    x_df = pd.DataFrame([[features_dict[c] for c in cols]], columns=cols)

    if sklearn_model is not None:
        pred = float(sklearn_model.predict(x_df)[0])
    else:
        x_arr = x_df.to_numpy(dtype=float)[0]
        mean = np.array(weights["scaler_mean"], dtype=float)
        scale = np.array(weights["scaler_scale"], dtype=float)
        coefs = np.array(weights["coefficients"], dtype=float)
        intercept = float(weights["intercept"])
        x_scaled = (x_arr - mean) / scale
        pred = float(np.dot(x_scaled, coefs) + intercept)

    # Per-feature dollar contribution relative to dataset mean home
    mean = np.array(weights["scaler_mean"], dtype=float)
    scale = np.array(weights["scaler_scale"], dtype=float)
    coefs = np.array(weights["coefficients"], dtype=float)
    x_arr = x_df.to_numpy(dtype=float)[0]
    contributions = ((x_arr - mean) / scale) * coefs

    return max(pred, 50000.0), dict(zip(cols, contributions))


if not WEIGHTS_PATH.exists():
    st.error(
        "Model artifacts not found in `model/`. Run Project 04 (`ml_models.ipynb`) first "
        "or verify `model/model_weights.json` exists."
    )
    st.stop()

weights, sklearn_model, backend_name = load_model_artifacts()
metrics = weights["metrics"]

st.title("🏠 House Price Predictor — Interactive ML Web App")
st.caption(
    "InternCircle Project 05 • Deploying the Scikit-Learn Linear Regression model trained in Project 04"
)

with st.sidebar:
    st.header("Property Features")
    st.write("Adjust the sliders below for real-time price predictions:")

    area_sqft = st.slider("Living Area (sq ft)", min_value=700, max_value=4400, value=2100, step=50)
    bedrooms = st.slider("Bedrooms", min_value=1, max_value=6, value=3, step=1)
    bathrooms = st.slider("Bathrooms", min_value=1.0, max_value=4.5, value=2.5, step=0.5)
    stories = st.slider("Stories", min_value=1, max_value=3, value=2, step=1)
    house_age_years = st.slider("House Age (years)", min_value=0, max_value=60, value=12, step=1)
    garage_cars = st.slider("Garage Capacity (cars)", min_value=0, max_value=3, value=2, step=1)
    distance_to_city_km = st.slider(
        "Distance to City Center (km)", min_value=1.0, max_value=35.0, value=8.5, step=0.5
    )
    neighborhood_score = st.slider(
        "Neighborhood Quality Score (1–10)", min_value=1, max_value=10, value=7, step=1
    )
    has_pool = st.checkbox("Includes Swimming Pool", value=False)

user_features = {
    "area_sqft": area_sqft,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "house_age_years": house_age_years,
    "garage_cars": garage_cars,
    "distance_to_city_km": distance_to_city_km,
    "neighborhood_score": neighborhood_score,
    "has_pool": int(has_pool),
}

predicted_price, contributions = predict_price(user_features, weights, sklearn_model)
mae = metrics["mae"]
low_est = max(50000.0, predicted_price - mae)
high_est = predicted_price + mae
price_per_sqft = predicted_price / area_sqft

col1, col2, col3 = st.columns(3)
col1.metric("Estimated Market Price", f"${predicted_price:,.0f}")
col2.metric("Expected Range (± MAE)", f"${low_est:,.0f} – ${high_est:,.0f}")
col3.metric("Price per Sq Ft", f"${price_per_sqft:,.0f} / sq ft")

st.divider()

left_col, right_col = st.columns([1.3, 1.0])

with left_col:
    st.subheader("How Each Feature Impacts This Price")
    st.caption("Dollar difference relative to an average home in the training dataset")
    pretty_labels = {
        "area_sqft": "Living Area (sq ft)",
        "bedrooms": "Bedrooms",
        "bathrooms": "Bathrooms",
        "stories": "Stories",
        "house_age_years": "House Age",
        "garage_cars": "Garage Spaces",
        "distance_to_city_km": "Distance to City",
        "neighborhood_score": "Neighborhood Score",
        "has_pool": "Swimming Pool",
    }
    contrib_df = pd.DataFrame({
        "Feature": [pretty_labels[k] for k in contributions],
        "Price Impact ($)": [round(v, 0) for v in contributions.values()],
    }).sort_values("Price Impact ($)", ascending=False)
    st.bar_chart(contrib_df.set_index("Feature"), color="#2a9d8f")

with right_col:
    st.subheader("Selected Property Summary")
    summary_df = pd.DataFrame({
        "Feature": [pretty_labels[k] for k in user_features],
        "Selected Value": [
            f"{area_sqft:,} sq ft",
            str(bedrooms),
            str(bathrooms),
            str(stories),
            f"{house_age_years} yrs",
            f"{garage_cars} cars",
            f"{distance_to_city_km} km",
            f"{neighborhood_score} / 10",
            "Yes" if has_pool else "No",
        ],
    })
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

with st.expander("Model Details & Evaluation Metrics (from Project 04)"):
    m1, m2, m3 = st.columns(3)
    m1.metric("Test R² Score", f"{metrics['r2']:.4f}")
    m2.metric("Test MAE", f"${metrics['mae']:,.2f}")
    m3.metric("Test RMSE", f"${metrics['rmse']:,.2f}")
    st.write(f"**Model:** {weights['model_name']}")
    st.write(f"**Inference Backend:** {backend_name}")
