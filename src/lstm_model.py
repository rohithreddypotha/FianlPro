import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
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
print("Loading processed data...")

X_train = np.load(os.path.join(PROCESSED_PATH, "X_train.npy"))
X_test = np.load(os.path.join(PROCESSED_PATH, "X_test.npy"))
y_train = np.load(os.path.join(PROCESSED_PATH, "y_train.npy"))
y_test = np.load(os.path.join(PROCESSED_PATH, "y_test.npy"))

# =========================
# Reduce dataset size (IMPORTANT)
# =========================
print("Reducing dataset size for LSTM training...")

X_train = X_train[:500000]
y_train = y_train[:500000]

# =========================
# Reshape for LSTM
# =========================
print("Reshaping data for LSTM...")

X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

num_classes = len(np.unique(y_train))

print("Training shape:", X_train.shape)

# =========================
# Build LSTM Model
# =========================
print("Building LSTM model...")

model = Sequential()

model.add(LSTM(64, input_shape=(1, X_train.shape[2]), return_sequences=False))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(num_classes, activation='softmax'))

# =========================
# Compile
# =========================
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# Train
# =========================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

print("Training LSTM model...")

history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=512,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# =========================
# Evaluate
# =========================
print("Evaluating model...")

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("LSTM model completed successfully!")
model.save("models/lstm_model.keras")

