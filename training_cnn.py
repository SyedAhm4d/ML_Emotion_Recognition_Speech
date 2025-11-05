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

df = pd.read_csv(r".\processed_features.csv")

X_data = []
y_labels = []
for index, row in tqdm(df.iterrows()):
    features = ast.literal_eval(row['features'])
    if features is not None:
        X_data.append(features)
        y_labels.append(row['emotion'])

X = np.array(X_data)
y = np.array(y_labels)

print(f"X shape before transpose: {X.shape}")
X = X.transpose(0, 2, 1)
print(f"X shape after transpose: {X.shape}")


encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(encoder.classes_)


y_onehot = to_categorical(y_encoded, num_classes=num_classes)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_onehot,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded 
)

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")

model = Sequential()
input_shape = (X_train.shape[1], X_train.shape[2])

model.add(Input(shape=input_shape))
model.add(Conv1D(64, kernel_size=5, strides=1, padding='same', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.2))

model.add(Conv1D(128, kernel_size=5, strides=1, padding='same', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.2))


model.add(LSTM(128))
model.add(Dropout(0.3))


model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(num_classes, activation='softmax'))

model.summary()


model.compile(
    loss='categorical_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=['accuracy']
)

print("Training model...")
history = model.fit(
    X_train,
    y_train,
    batch_size=32,
    epochs=50, 
    validation_data=(X_test, y_test),
    verbose=1
)


print("Evaluating model...")
score = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {score[0]:.4f}")
print(f"Test accuracy: {score[1]*100:.2f}%")


y_pred_probs = model.predict(X_test)
y_pred_labels = np.argmax(y_pred_probs, axis=1) 
y_test_labels = np.argmax(y_test, axis=1) 

print("\nClassification Report:")
print(classification_report(y_test_labels, y_pred_labels, target_names=encoder.classes_))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test_labels, y_pred_labels)
print(cm)