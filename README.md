# Project 05: Streamlit Interactive ML Web App

## Objective
Deploy the trained **House Price Prediction** model from Project 04 into an interactive **Streamlit** web application with real-time sliders, price range estimates, and per-feature price impact breakdown.

## Files
- `app.py` — Streamlit web application
- `model/house_price_model.pkl` — Trained Scikit-Learn pipeline exported from Project 04
- `model/model_weights.json` — Portable model coefficients, scaler stats, and evaluation metrics
- `requirements.txt` — Python dependencies

## How to Run
Activate your Streamlit environment (`Streamlitenv` in Anaconda) and run:
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (usually `http://localhost:8501`).
