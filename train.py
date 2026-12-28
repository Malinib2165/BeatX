import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ============================================================
# SETTINGS
# ============================================================

DATA_FILE = "notes.pkl"
MODEL_FILE = "music_model.keras"

# Start with a manageable amount
MAX_SEQUENCES = 20000

# ============================================================
# LOAD DATA
# ============================================================

print("Loading preprocessed data...")

with open(DATA_FILE, "rb") as file:
    sequences = pickle.load(file)

print(f"Total sequences available: {len(sequences)}")

# Use only a subset for the first training
sequences = sequences[:MAX_SEQUENCES]

print(f"Using {len(sequences)} sequences for training.")

# ============================================================
# CREATE VOCABULARY
# ============================================================

print("Creating vocabulary...")

all_notes = []

for sequence in sequences:
    all_notes.extend(sequence)

unique_notes = sorted(set(all_notes))

note_to_int = {
    note: number
    for number, note in enumerate(unique_notes)
}

int_to_note = {
    number: note
    for note, number in note_to_int.items()
}

print(f"Unique musical events: {len(unique_notes)}")

# ============================================================
# CREATE TRAINING DATA
# ============================================================

print("Creating training arrays...")

X = []
y = []

for sequence in sequences:

    input_sequence = sequence[:-1]
    output_note = sequence[-1]

    X.append([
        note_to_int[note]
        for note in input_sequence
    ])

    y.append(
        note_to_int[output_note]
    )

X = np.array(X)
y = np.array(y)

# Normalize input
X = X / float(len(unique_notes))

# Reshape for LSTM
X = np.reshape(
    X,
    (X.shape[0], X.shape[1], 1)
)

# One-hot encode output
y = to_categorical(
    y,
    num_classes=len(unique_notes)
)

print("X shape:", X.shape)
print("y shape:", y.shape)

# ============================================================
# BUILD MODEL
# ============================================================

print("Building LSTM model...")

model = Sequential([

    LSTM(
        256,
        input_shape=(
            X.shape[1],
            X.shape[2]
        ),
        return_sequences=True
    ),

    Dropout(0.3),

    LSTM(256),

    Dropout(0.3),

    Dense(
        len(unique_notes),
        activation="softmax"
    )
])

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

model.summary()

# ============================================================
# TRAIN
# ============================================================

print("=" * 60)
print("STARTING MUSIC MODEL TRAINING")
print("=" * 60)

model.fit(
    X,
    y,
    epochs=20,
    batch_size=64,
    validation_split=0.1
)

# ============================================================
# SAVE MODEL
# ============================================================

model.save(MODEL_FILE)

# Save vocabulary
with open("vocabulary.pkl", "wb") as file:
    pickle.dump(
        {
            "note_to_int": note_to_int,
            "int_to_note": int_to_note
        },
        file
    )

print("=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print(f"Model saved as: {MODEL_FILE}")
print("Vocabulary saved as: vocabulary.pkl")