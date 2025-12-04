import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout # Added Dropout here
from tensorflow.keras.callbacks import TensorBoard

# Path for exported data, numpy arrays
DATA_PATH = os.path.join('MP_Data') 

# Actions that we try to detect
# NOTE: If you added 'help' or other words, add them to this list now!
actions = np.array(['Hello', 'Thank You', 'I Love You', '67'])

# Thirty videos worth of data
no_sequences = 30

# Videos are going to be 30 frames in length
sequence_length = 30

label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

# Load data
for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequence_length):
            # Load the .npy file for each frame
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

# --- IMPROVED MODEL ARCHITECTURE ---
model = Sequential()

# Layer 1: LSTM with 64 neurons
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,126)))

# Layer 2: LSTM with 128 neurons
model.add(LSTM(128, return_sequences=True, activation='relu'))

# Layer 3: LSTM with 64 neurons (Compression)
model.add(LSTM(64, return_sequences=False, activation='relu'))

# NEW: Dropout Layer (Ignores 20% of neurons to prevent memorization)
model.add(Dropout(0.2))

# Layer 4: Dense Layer
model.add(Dense(64, activation='relu'))

# NEW: Dropout Layer
model.add(Dropout(0.2))

# Layer 5: Dense Layer
model.add(Dense(32, activation='relu'))

# Output Layer
model.add(Dense(actions.shape[0], activation='softmax'))

# Compile
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# Train
model.fit(X_train, y_train, epochs=200, callbacks=[TensorBoard(log_dir='Logs')])

# Save
model.save('action.h5')