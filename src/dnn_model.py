import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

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

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

input_dim = X_train.shape[1]
num_classes = len(np.unique(y_train))

# =========================
# Compute Class Weights
# =========================
print("Computing class weights...")

classes = np.unique(y_train)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=y_train
)

class_weight_dict = dict(zip(classes, class_weights))
print("Class Weights:", class_weight_dict)

# =========================
# Build DNN Model
# =========================
print("Building DNN model...")

model = Sequential()

model.add(Dense(128, activation='relu', input_dim=input_dim))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(32, activation='relu'))
model.add(Dropout(0.2))

# Final Layer for Multi-Class
model.add(Dense(num_classes, activation='softmax'))

# =========================
# Compile Model
# =========================
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# Callbacks
# =========================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    os.path.join(MODEL_PATH, "dnn_model.h5"),
    monitor='val_accuracy',
    save_best_only=True
)

# =========================
# Train Model
# =========================
print("Training model...")

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=1024,
    validation_split=0.2,
    class_weight=class_weight_dict,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# =========================
# Evaluate Model
# =========================
print("Evaluating model...")

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("DNN model training completed successfully!")
model.save("models/dnn_model.keras")
