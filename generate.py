import argparse
import json
import pickle
import random
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from music21 import chord, note, stream, tempo
from tensorflow.keras.models import load_model


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "music_model.keras"
VOCABULARY_FILE = PROJECT_DIR / "vocabulary.pkl"
SEQUENCE_LENGTH = 50
MODEL_SEQUENCE_LENGTH = 49


def remove_incompatible_config(value):
    if isinstance(value, dict):
        return {
            key: remove_incompatible_config(item)
            for key, item in value.items()
            if key not in {"input_axes", "output_axes", "quantization_config"}
        }
    if isinstance(value, list):
        return [remove_incompatible_config(item) for item in value]
    return value


def load_compatible_model():
    with tempfile.TemporaryDirectory() as temporary_directory:
        patched_model = Path(temporary_directory) / "music_model.keras"
        with zipfile.ZipFile(MODEL_FILE, "r") as source:
            with zipfile.ZipFile(patched_model, "w") as destination:
                for item in source.infolist():
                    data = source.read(item.filename)
                    if item.filename == "config.json":
                        config = json.loads(data)
                        data = json.dumps(
                            remove_incompatible_config(config),
                        ).encode("utf-8")
                    destination.writestr(item, data)
        return load_model(patched_model)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate MIDI with Beat X.")
    parser.add_argument("--length", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "generated_music.mid")
    args = parser.parse_args()

    if args.length < 1:
        parser.error("--length must be at least 1")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than 0")

    return args


def load_vocabulary():
    with VOCABULARY_FILE.open("rb") as file:
        vocabulary = pickle.load(file)

    if isinstance(vocabulary, dict) and {
        "note_to_int",
        "int_to_note",
    }.issubset(vocabulary):
        return vocabulary["note_to_int"], vocabulary["int_to_note"]

    if all(isinstance(value, int) for value in vocabulary.values()):
        note_to_int = vocabulary
        return note_to_int, {value: key for key, value in note_to_int.items()}

    if all(isinstance(key, int) for key in vocabulary.keys()):
        int_to_note = vocabulary
        return {value: key for key, value in int_to_note.items()}, int_to_note

    raise ValueError("Unknown vocabulary format.")


def create_midi(generated_notes, output_file):
    output = stream.Stream()
    output.append(tempo.MetronomeMark(number=100))
    offset = 0.0
    valid_events = 0

    for item in generated_notes:
        try:
            if "." in str(item):
                musical_item = chord.Chord(str(item).split("."))
            else:
                musical_item = note.Note(str(item))

            musical_item.quarterLength = 0.5
            output.insert(offset, musical_item)
            offset += 0.5
            valid_events += 1
        except Exception as error:
            print(f"Skipping invalid event {item}: {error}")

    if valid_events == 0:
        raise RuntimeError("No valid musical events were created.")

    output.write("midi", fp=str(output_file))
    print(f"Generated {valid_events} valid musical events.")
    print(f"MIDI file: {output_file}")


def main():
    args = parse_args()
    print("Loading Beat X model...")
    model = load_compatible_model()

    note_to_int, int_to_note = load_vocabulary()
    all_notes = list(note_to_int.keys())
    start_sequence = random.choices(all_notes, k=SEQUENCE_LENGTH)
    pattern = [note_to_int[musical_note] for musical_note in start_sequence]
    generated_notes = []

    print(f"Generating {args.length} musical events...")
    for _ in range(args.length):
        input_sequence = np.array(
            pattern[-MODEL_SEQUENCE_LENGTH:],
            dtype=np.int32,
        )
        input_sequence = input_sequence.reshape(1, MODEL_SEQUENCE_LENGTH)
        prediction = np.asarray(model.predict(input_sequence, verbose=0)[0], dtype="float64")
        prediction = np.log(prediction + 1e-8) / args.temperature
        prediction = np.exp(prediction - np.max(prediction))
        probabilities = prediction / np.sum(prediction)
        predicted_index = int(np.random.choice(len(probabilities), p=probabilities))
        generated_notes.append(int_to_note[predicted_index])
        pattern.append(predicted_index)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    create_midi(generated_notes, args.output)


if __name__ == "__main__":
    main()
