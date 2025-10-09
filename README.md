SONAR Rock vs Mine: Robust Evaluation + GUI

This adds:
- Stratified K-fold cross-validation with metrics and CV confusion matrix
- Learning curve to diagnose potential overfitting/underfitting
- Proper train/validation/test split with simple hyperparameter search
- Optional evaluation on external/unknown CSV
- Model persistence (joblib) and a simple Streamlit GUI

Setup

```bash
pip install -r requirements.txt
```

Run robust evaluation

```bash
# from the project folder SONAR-Rock-and-Mine-Prediction-Using-Machine-Learning
python evaluate.py --data Sonar_data.csv
# to include external data (must have label in column 60 as R/M):
python evaluate.py --data Sonar_data.csv --external SONAR_ROCK_MINE.csv
```

Artifacts saved under `reports/`:
- confusion_matrix_cv.png
- learning_curve.png
- confusion_matrix_val.png
- confusion_matrix_test.png

Model saved to `models/sonar_svc.joblib`.

Launch GUI (Streamlit)

```bash
streamlit run app.py
```

- Single input: type 60 features (columns 0–59)
- Batch: upload a CSV with 60 feature columns (no label column). The app returns predictions.

Notes for Overfitting Diagnosis
- Compare train/validation/test accuracy. Large gaps indicate overfitting.
- Inspect the learning curve. If training accuracy is high but cross-val low, add more data or regularize (smaller C or larger gamma control for SVC), or try simpler models.
- Use the optional external evaluation to simulate unknown data performance.


