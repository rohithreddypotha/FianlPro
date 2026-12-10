import matplotlib.pyplot as plt

# =========================
# Model Names
# =========================
models = ["DNN", "LSTM", "XGBoost"]

# =========================
# Replace these with YOUR exact results if needed
# =========================
dnn_accuracy = 0.6079
lstm_accuracy = 0.9868
xgb_accuracy = 0.9949

accuracies = [dnn_accuracy, lstm_accuracy, xgb_accuracy]

# =========================
# Create Bar Chart
# =========================
plt.figure(figsize=(8, 6))
bars = plt.bar(models, accuracies)

plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Comparison of DNN, LSTM and XGBoost Models")

plt.ylim(0, 1.05)

# =========================
# Add Accuracy Values on Top
# =========================
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height,
             f"{height:.4f}",
             ha='center',
             va='bottom')

plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt

models = ["DNN", "LSTM", "XGBoost", "Hybrid"]
accuracies = [0.6079, 0.9868, 0.9988, 0.9952] 

plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.95, 1.0)
plt.show()