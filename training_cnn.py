import pandas as pd
import numpy as np
import ast
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# --- TensorFlow and Keras Imports ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import (
    Dense, 
    Dropout, 
    Activation, 
    Input,
    Conv1D, 
    MaxPooling1D, 
    LSTM, 
    BatchNormalization
)

# --- 1. Load and Prepare Data (Slightly Different) ---

# Assume you have a CSV with 'filepath' and 'emotion'
# You will build your X and y in a loop this time
df = pd.read_csv(r".\processed_features.csv")

# This is where you would loop through your files
# For this example, I'll simulate loading the data
# In your real code, you'd do this:
#
X_data = []
y_labels = []
for index, row in tqdm(df.iterrows()):
    features = ast.literal_eval(row['features'])
    if features is not None:
        X_data.append(features)
        y_labels.append(row['emotion'])

X = np.array(X_data)
y = np.array(y_labels)

"""    # ---
    # Let's simulate data of the correct shape for this example
    # (Replace this with your actual loop above)
    # ---
    # num_samples = len(df)
    # n_features = 40  # n_mfcc
    # max_pad_len = 175 # from our function
    # X = np.random.rand(num_samples, n_features, max_pad_len) # Simulated X
    # y = df['emotion'].values # Real labels from your CSV
    # --- End Simulation ---
"""

# ---
# ! **CRITICAL**: Reshape X for Keras
# Keras expects (samples, time_steps, features)
# Our MFCCs are (features, time_steps), so we must 'transpose'
# ---
print(f"X shape before transpose: {X.shape}")
X = X.transpose(0, 2, 1)  # New shape: (num_samples, max_pad_len, n_features)
print(f"X shape after transpose: {X.shape}")

# --- 2. Encode Labels (Two Steps!) ---

# Step 2a: Label Encoding (text to number)
# "happy" -> 2
# "sad" -> 5
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(encoder.classes_)

# Step 2b: One-Hot Encoding (for Keras)
# 2 -> [0, 0, 1, 0, 0, 0]
# 5 -> [0, 0, 0, 0, 0, 1]
# This is required for 'categorical_crossentropy'
y_onehot = to_categorical(y_encoded, num_classes=num_classes)

# --- 3. Split the Data ---
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_onehot, # Use the one-hot labels
    test_size=0.2,
    random_state=42,
    stratify=y_encoded # Stratify by the original encoded labels
)

print(f"X_train shape: {X_train.shape}") # (num_train, 175, 40)
print(f"y_train shape: {y_train.shape}") # (num_train, num_classes)

# --- 4. Define the Model Architecture (CNN + LSTM) ---
model = Sequential()
input_shape = (X_train.shape[1], X_train.shape[2]) # (175, 40)

# 1D CNN layers
model.add(Input(shape=input_shape))
model.add(Conv1D(64, kernel_size=5, strides=1, padding='same', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.2))

model.add(Conv1D(128, kernel_size=5, strides=1, padding='same', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.2))

# LSTM layer
model.add(LSTM(128))
model.add(Dropout(0.3))

# Final Dense (fully connected) layers
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(num_classes, activation='softmax')) # Output layer

model.summary()

# --- 5. Compile the Model ---
model.compile(
    loss='categorical_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=['accuracy']
)

# --- 6. Train the Model ---
# This will show a REAL-TIME progress bar for each epoch!
print("Training model...")
history = model.fit(
    X_train,
    y_train,
    batch_size=32,
    epochs=50, # Start with 50-100 epochs
    validation_data=(X_test, y_test),
    verbose=1 # This shows the progress bar
)

# --- 7. Evaluate the Model ---
print("Evaluating model...")
score = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {score[0]:.4f}")
print(f"Test accuracy: {score[1]*100:.2f}%")

# --- 8. Get Classification Report and Confusion Matrix ---
# We need to convert predictions (one-hot) back to simple labels (1D)
y_pred_probs = model.predict(X_test)
y_pred_labels = np.argmax(y_pred_probs, axis=1) # Get the class with max prob
y_test_labels = np.argmax(y_test, axis=1) # Convert one-hot test data back

print("\nClassification Report:")
print(classification_report(y_test_labels, y_pred_labels, target_names=encoder.classes_))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test_labels, y_pred_labels)
print(cm)