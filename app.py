import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_resource
def load_model(model_path: str):
    if not os.path.exists(model_path):
        st.error("Model file not found. Please run evaluate.py to train and save the model.")
        return None
    return joblib.load(model_path)["model"]


def predict_single(model, features: np.ndarray) -> int:
    pred = model.predict(features.reshape(1, -1))
    return int(pred[0])


def predict_batch(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict(df.values)


def main():
    st.title("SONAR Rock vs Mine - Demo App")
    st.write("This app uses an SVC model with scaling, trained via cross-validation.")

    default_model_path = os.path.join("models", "sonar_svc.joblib")
    model_path = st.text_input("Model path", value=default_model_path)
    model = load_model(model_path)

    tab1, tab2 = st.tabs(["Single Input", "Batch CSV"]) 

    with tab1:
        st.subheader("Single Sample Prediction")
        st.caption("Enter 60 numeric features (same order as dataset columns 0-59).")

        cols = st.columns(3)
        inputs = []
        for i in range(60):
            with cols[i % 3]:
                val = st.number_input(f"Feature {i}", value=0.0, step=0.001, format="%.6f")
                inputs.append(val)

        if st.button("Predict single"):
            if model is None:
                st.stop()
            x = np.array(inputs, dtype=float)
            label = predict_single(model, x)
            if label == 1:
                st.success("Predicted: Mine (1)")
            else:
                st.info("Predicted: Rock (0)")

    with tab2:
        st.subheader("Batch CSV Prediction")
        st.caption("Upload a CSV with 60 feature columns (no label column).")
        file = st.file_uploader("Upload CSV", type=["csv"]) 
        if file is not None:
            try:
                df = pd.read_csv(file, header=None)
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")
                st.stop()

            if df.shape[1] != 60:
                st.error(f"Expected 60 feature columns, got {df.shape[1]}.")
                st.stop()

            if model is None:
                st.stop()

            preds = predict_batch(model, df)
            out = df.copy()
            out["prediction"] = preds
            st.dataframe(out.head(20))

            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button("Download predictions", data=csv_bytes, file_name="predictions.csv", mime="text/csv")


if __name__ == "__main__":
    main()


