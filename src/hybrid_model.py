import numpy as np
import xgboost as xgb
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report

print("Loading test data...")

# =========================
# Load Saved Train/Test Splits
# =========================
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

print("Loading trained models...")

# =========================
# Load XGBoost Model
# =========================
xgb_model = xgb.XGBClassifier()
xgb_model.load_model("models/xgboost_model.json")

# =========================
# Load LSTM Model
# =========================
lstm_model = tf.keras.models.load_model("models/lstm_model.keras")

# =========================
# Prepare Data for LSTM
# =========================
X_test_lstm = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

print("Generating predictions...")

# =========================
# Get Probabilities
# =========================
xgb_probs = xgb_model.predict_proba(X_test)
lstm_probs = lstm_model.predict(X_test_lstm)

# =========================
# Hybrid Weighted Average
# =========================
alpha = 0.6   # weight for XGBoost
beta = 0.4    # weight for LSTM

hybrid_probs = (alpha * xgb_probs) + (beta * lstm_probs)

# Final Prediction
y_pred = np.argmax(hybrid_probs, axis=1)

# =========================
# Evaluation
# =========================
accuracy = accuracy_score(y_test, y_pred)

print("\nHybrid Model Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nHybrid model completed successfully!")

import joblib

# =========================
# Save Hybrid Configuration
# =========================
hybrid_config = {
    "alpha": alpha,
    "beta": beta
}

joblib.dump(hybrid_config, "models/hybrid_model.keras")

print("Hybrid model configuration saved successfully!")