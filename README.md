# Beat X

Beat X is an AI-powered MIDI music generator with a Streamlit interface. It
uses a trained LSTM model and a musical-event vocabulary to generate new
sequences that can be downloaded for use in a DAW or MIDI player.

## Features

- Polished Streamlit interface
- Adjustable musical-event length
- Adjustable creativity/temperature
- Trained TensorFlow/Keras LSTM model
- MIDI file download
- Command-line generation support

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown by Streamlit, normally
`http://localhost:8501`.

## Generate from the command line

```powershell
python generate.py --length 200 --temperature 1.2 --output generated_music.mid
```

## Project files

- `app.py` - Beat X Streamlit interface
- `generate.py` - model loading and MIDI generation
- `music_model.keras` - trained LSTM model
- `vocabulary.pkl` - musical-event vocabulary
- `train.py` - model training pipeline
- `preprocess.py` - MAESTRO MIDI preprocessing pipeline
