import subprocess
import sys
from pathlib import Path

import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "music_model.keras"
VOCABULARY_FILE = PROJECT_DIR / "vocabulary.pkl"
OUTPUT_FILE = PROJECT_DIR / "generated_music.mid"

PRESETS = {
    "Balanced": {
        "length": 200,
        "temperature": 1.2,
        "description": "A versatile starting point for most ideas.",
    },
    "Short & focused": {
        "length": 100,
        "temperature": 0.9,
        "description": "A concise sequence with more predictable patterns.",
    },
    "Long & adventurous": {
        "length": 400,
        "temperature": 1.6,
        "description": "A longer sequence with more experimental choices.",
    },
}


def apply_preset():
    preset = st.session_state.preset
    if preset == "Custom":
        return

    st.session_state.generate_length = PRESETS[preset]["length"]
    st.session_state.temperature = PRESETS[preset]["temperature"]


def mark_custom():
    st.session_state.preset = "Custom"


def reset_controls():
    st.session_state.preset = "Balanced"
    st.session_state.generate_length = PRESETS["Balanced"]["length"]
    st.session_state.temperature = PRESETS["Balanced"]["temperature"]


st.session_state.setdefault("preset", "Balanced")
st.session_state.setdefault("generate_length", PRESETS["Balanced"]["length"])
st.session_state.setdefault("temperature", PRESETS["Balanced"]["temperature"])


st.set_page_config(
    page_title="Beat X",
    page_icon="🎧",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(0, 229, 255, 0.16), transparent 28%),
            radial-gradient(circle at 88% 18%, rgba(255, 45, 123, 0.16), transparent 30%),
            #080b12;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    .hero {
        padding: 3rem 3.2rem;
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 28px;
        background: linear-gradient(120deg, rgba(18,23,36,0.96), rgba(11,14,24,0.88));
        box-shadow: 0 24px 70px rgba(0,0,0,0.35);
    }
    .hero h1 {
        margin: 0;
        color: #ffffff;
        font-size: clamp(2.8rem, 6vw, 5.2rem);
        letter-spacing: -0.06em;
        line-height: 0.95;
    }
    .hero p {
        max-width: 670px;
        margin: 1.2rem 0 0;
        color: #aeb8cc;
        font-size: 1.12rem;
        line-height: 1.65;
    }
    .brand {
        color: #00e5ff;
        text-shadow: 0 0 30px rgba(0,229,255,0.38);
    }
    .card {
        padding: 1.4rem;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 18px;
        background: rgba(17,22,34,0.86);
    }
    .success-box {
        padding: 1.2rem 1.4rem;
        border: 1px solid rgba(0,229,255,0.28);
        border-radius: 16px;
        background: rgba(0,229,255,0.08);
    }
    div.stButton > button {
        height: 3.45rem;
        border: none;
        border-radius: 14px;
        background: linear-gradient(90deg, #00d9ef, #00a9ff);
        color: #051014;
        font-weight: 800;
        letter-spacing: 0.02em;
    }
    div.stButton > button:hover {
        border: none;
        color: #051014;
        box-shadow: 0 10px 30px rgba(0,217,239,0.24);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <section class="hero">
        <h1><span class="brand">BEAT</span> X</h1>
        <p>
            Turn a deep-learning model into fresh MIDI ideas. Shape the length and
            creativity, generate a new sequence, and download it for your DAW.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.write("")
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown("### Create a new beat")

    preset_column, reset_column = st.columns([3, 1])
    with preset_column:
        st.selectbox(
            "Generation preset",
            options=[*PRESETS, "Custom"],
            key="preset",
            on_change=apply_preset,
        )
    with reset_column:
        st.write("")
        st.button(
            "Reset",
            on_click=reset_controls,
            use_container_width=True,
            help="Restore the balanced preset and default settings.",
        )

    if st.session_state.preset == "Custom":
        st.caption("Custom settings — adjust the sliders below.")
    else:
        st.caption(PRESETS[st.session_state.preset]["description"])

    generate_length = st.slider(
        "Musical events",
        min_value=50,
        max_value=500,
        value=200,
        step=50,
        key="generate_length",
        on_change=mark_custom,
        help="More events create a longer MIDI sequence.",
    )
    temperature = st.slider(
        "Creativity",
        min_value=0.7,
        max_value=1.8,
        value=1.2,
        step=0.1,
        key="temperature",
        on_change=mark_custom,
        help="Higher values make the model choose less predictable events.",
    )

    generate_clicked = st.button(
        "Generate with Beat X",
        use_container_width=True,
        type="primary",
    )

with right:
    st.markdown("### Studio status")
    st.markdown(
        """
        <div class="card">
            <strong>Model</strong><br>
            LSTM music sequence<br><br>
            <strong>Output</strong><br>
            Standard MIDI (.mid)<br><br>
            <strong>Sequence memory</strong><br>
            50 musical events
        </div>
        """,
        unsafe_allow_html=True,
    )

    if MODEL_FILE.exists() and VOCABULARY_FILE.exists():
        st.caption("Model and vocabulary are ready.")
    else:
        st.error("Model files are missing from the project folder.")


if generate_clicked:
    if not MODEL_FILE.exists() or not VOCABULARY_FILE.exists():
        st.error("Beat X cannot generate music because its model files are missing.")
    else:
        with st.spinner("Composing your MIDI sequence..."):
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "generate.py"),
                    "--length",
                    str(generate_length),
                    "--temperature",
                    str(temperature),
                    "--output",
                    str(OUTPUT_FILE),
                ],
                cwd=str(PROJECT_DIR),
                capture_output=True,
                text=True,
            )

        if result.returncode != 0:
            st.error("Beat X could not complete the generation.")
            st.code(result.stderr or result.stdout)
        elif OUTPUT_FILE.exists():
            file_size = OUTPUT_FILE.stat().st_size
            st.markdown(
                f"""
                <div class="success-box">
                    <strong>Beat ready.</strong><br>
                    {generate_length} events · {file_size / 1024:.2f} KB MIDI
                </div>
                """,
                unsafe_allow_html=True,
            )
            with open(OUTPUT_FILE, "rb") as midi_file:
                st.download_button(
                    "Download generated MIDI",
                    data=midi_file,
                    file_name="beat-x.mid",
                    mime="audio/midi",
                    use_container_width=True,
                )
        else:
            st.error("The generator finished without creating a MIDI file.")


st.write("")
st.caption("Beat X · AI-powered MIDI generation")
