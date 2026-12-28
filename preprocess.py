import os
import pickle
from music21 import converter, note, chord

# ============================================================
# SETTINGS
# ============================================================

DATASET_PATH = "maestro-v3.0.0"
OUTPUT_FILE = "notes.pkl"

SEQUENCE_LENGTH = 50

# ============================================================
# EXTRACT NOTES
# ============================================================

def get_notes():

    notes = []

    print("Starting MIDI preprocessing...")
    print("=" * 50)

    midi_files = []

    # Search all year folders
    for root, dirs, files in os.walk(DATASET_PATH):

        for file in files:

            if file.lower().endswith((".mid", ".midi")):

                midi_files.append(
                    os.path.join(root, file)
                )

    print(f"Found {len(midi_files)} MIDI files.")
    print("=" * 50)

    # Process MIDI files
    for index, file_path in enumerate(midi_files):

        try:

            print(
                f"Processing {index + 1}/{len(midi_files)}: "
                f"{os.path.basename(file_path)}"
            )

            midi = converter.parse(file_path)

            notes_to_parse = midi.flatten().notes

            for element in notes_to_parse:

                # Single note
                if isinstance(element, note.Note):

                    notes.append(
                        str(element.pitch)
                    )

                # Chord
                elif isinstance(element, chord.Chord):

                    chord_notes = ".".join(
                        str(n.pitch)
                        for n in element.notes
                    )

                    notes.append(chord_notes)

        except Exception as error:

            print(
                "Could not process:",
                os.path.basename(file_path)
            )

            print("Reason:", error)

    print("=" * 50)
    print(f"Total musical events extracted: {len(notes)}")

    return notes


# ============================================================
# CREATE SEQUENCES
# ============================================================

def create_sequences(notes):

    sequences = []

    for i in range(
        len(notes) - SEQUENCE_LENGTH
    ):

        sequence = notes[
            i:i + SEQUENCE_LENGTH
        ]

        sequences.append(sequence)

    return sequences


# ============================================================
# MAIN
# ============================================================

def main():

    notes = get_notes()

    if len(notes) < SEQUENCE_LENGTH:

        print(
            "ERROR: Not enough musical data."
        )

        return

    sequences = create_sequences(notes)

    print(
        f"Created {len(sequences)} sequences."
    )

    # Save processed data
    with open(
        OUTPUT_FILE,
        "wb"
    ) as file:

        pickle.dump(
            sequences,
            file
        )

    print("=" * 50)
    print(
        f"Preprocessed data saved as: {OUTPUT_FILE}"
    )
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
    