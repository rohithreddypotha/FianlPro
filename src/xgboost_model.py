import numpy as np
import os
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score

# =========================
# Paths
# =========================
PROCESSED_PATH = "data/processed/"
MODEL_PATH = "models/"
os.makedirs(MODEL_PATH, exist_ok=True)

# =========================
# Load Data
# =========================
print("Loading data...")

X_train = np.load(os.path.join(PROCESSED_PATH, "X_train.npy"))
X_test = np.load(os.path.join(PROCESSED_PATH, "X_test.npy"))
y_train = np.load(os.path.join(PROCESSED_PATH, "y_train.npy"))
y_test = np.load(os.path.join(PROCESSED_PATH, "y_test.npy"))

num_classes = len(np.unique(y_train))

# =========================
# Train XGBoost
# =========================
print("Training XGBoost model...")

model = xgb.XGBClassifier(
    objective='multi:softprob',   # ✅ IMPORTANT
    num_class=15,
    eval_metric='mlogloss',
    use_label_encoder=False
)

model.fit(X_train, y_train)

# =========================
# Evaluate
# =========================
print("Evaluating model...")

y_pred_probs = model.predict_proba(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

model.save_model("models/xgboost_model.json")

accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
