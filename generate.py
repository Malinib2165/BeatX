import argparse
import pickle
from pathlib import Path

import numpy as np
from music21 import Music21Exception, note, stream
from tensorflow import keras


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "music_model.keras"
VOCABULARY_FILE = PROJECT_DIR / "vocabulary.pkl"


def load_vocabulary(path):
    with path.open("rb") as vocabulary_file:
        vocabulary = pickle.load(vocabulary_file)

    if isinstance(vocabulary, dict):
        for key in ("token_to_index", "word_to_int", "stoi", "token_to_int"):
            if key in vocabulary and isinstance(vocabulary[key], dict):
                vocabulary = vocabulary[key]
                break

        if all(isinstance(key, str) for key in vocabulary):
            token_to_index = vocabulary
        else:
            token_to_index = {token: index for index, token in vocabulary.items()}
    elif isinstance(vocabulary, (list, tuple)):
        token_to_index = {token: index for index, token in enumerate(vocabulary)}
    else:
        raise ValueError("Vocabulary must be a dictionary or a sequence.")

    if not token_to_index:
        raise ValueError("Vocabulary is empty.")

    index_to_token = {index: token for token, index in token_to_index.items()}
    return token_to_index, index_to_token


def sample_next_token(probabilities, temperature):
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    probabilities = np.clip(probabilities, 1e-9, None)
    probabilities = np.log(probabilities) / temperature
    probabilities -= probabilities.max()
    probabilities = np.exp(probabilities)
    probabilities /= probabilities.sum()
    return int(np.random.choice(len(probabilities), p=probabilities))


def generate_indices(model, length, temperature):
    sequence_length = model.input_shape[1]
    seed = np.zeros((1, sequence_length), dtype=np.int32)

    for _ in range(length):
        prediction = model.predict(seed, verbose=0)
        if prediction.ndim == 3:
            prediction = prediction[:, -1, :]
        probabilities = prediction[0]
        next_index = sample_next_token(probabilities, temperature)
        seed = np.roll(seed, -1, axis=1)
        seed[0, -1] = next_index
        yield next_index


def token_to_note(token):
    if not isinstance(token, str):
        return None

    value = token.strip()
    if value.lower() in {"rest", "r", "pause"}:
        return note.Rest(quarterLength=0.5)

    if ":" in value:
        pitch, duration = value.rsplit(":", 1)
        try:
            return note.Note(pitch, quarterLength=float(duration))
        except (ValueError, Music21Exception):
            return None

    try:
        return note.Note(value, quarterLength=0.5)
    except (ValueError, Music21Exception):
        return None


def write_midi(tokens, output_path):
    score = stream.Stream()
    for token in tokens:
        musical_note = token_to_note(token)
        if musical_note is not None:
            score.append(musical_note)

    if not score.notesAndRests:
        raise ValueError("The model did not produce recognizable musical tokens.")

    score.write("midi", fp=str(output_path))


def main():
    parser = argparse.ArgumentParser(description="Generate a MIDI sequence.")
    parser.add_argument("--length", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.length <= 0:
        parser.error("--length must be greater than zero")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero")
    if not MODEL_FILE.exists():
        parser.error(f"Missing model file: {MODEL_FILE}")
    if not VOCABULARY_FILE.exists():
        parser.error(f"Missing vocabulary file: {VOCABULARY_FILE}")

    model = keras.models.load_model(MODEL_FILE)
    _, index_to_token = load_vocabulary(VOCABULARY_FILE)

    if len(index_to_token) != model.output_shape[-1]:
        raise ValueError(
            "Vocabulary size does not match the model output size "
            f"({len(index_to_token)} != {model.output_shape[-1]})."
        )

    indices = generate_indices(model, args.length, args.temperature)
    tokens = [index_to_token[index] for index in indices]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_midi(tokens, args.output)


if __name__ == "__main__":
    main()
