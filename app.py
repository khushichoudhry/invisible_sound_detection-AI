
import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal
import tempfile
import os
from io import BytesIO
from faster_whisper import WhisperModel

st.set_page_config(
    page_title="Invisible Sound Guardian AI",
    page_icon="🔊",
    layout="wide"
)

st.title("🔊 THE INVISIBLE SOUND GUARDIAN AI")
st.subheader("Listen. Recognize. Understand.")
st.write(
    "Record or upload audio. The AI will identify environmental "
    "sounds and convert spoken words into text."
)

# LOAD SOUND DETECTION MODEL

@st.cache_resource
def load_sound_model():
    model = hub.load("https://tfhub.dev/google/yamnet/1")
    class_map_path = model.class_map_path().numpy().decode("utf-8")
    class_names = pd.read_csv(class_map_path)
    return model, class_names

# LOAD SPEECH RECOGNITION MODEL

@st.cache_resource
def load_speech_model():
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

# AUDIO PREPROCESSING

def prepare_audio(audio_bytes):
    audio, sample_rate = sf.read(BytesIO(audio_bytes))

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    if sample_rate != 16000:
        audio = scipy.signal.resample_poly(
            audio,
            16000,
            sample_rate
        ).astype(np.float32)

    audio = np.clip(audio, -1.0, 1.0)

    return audio

# SOUND LABEL EXPLANATIONS

SOUND_HINTS = {
    "clapping": ["clapping", "applause"],
    "dog barking": ["dog", "bark"],
    "baby crying": ["baby cry", "infant cry"],
    "glass breaking": ["glass", "shatter"],
    "siren": ["siren"],
    "laughing": ["laughter", "giggle"],
    "coughing": ["cough"],
    "sneezing": ["sneeze"],
    "door knocking": ["knock"],
    "footsteps": ["walk, footsteps", "footsteps"],
    "whistling": ["whistling", "whistle"],
    "shouting / screaming": ["shout", "screaming", "yell"],
    "speaking": ["speech", "conversation", "narration"],
    "crying": ["crying, sobbing", "sobbing"],
    "alarm": ["alarm"],
    "vehicle": ["vehicle", "car", "truck", "motorcycle"],
    "music": ["music"],
    "cat voicing": ["cat voice"]
}


def friendly_label(label):
    label_lower = label.lower()

    for friendly_name, keywords in SOUND_HINTS.items():
        if any(keyword in label_lower for keyword in keywords):
            return friendly_name

    return label

# SOUND DETECTION

def detect_sounds(audio, model, class_names):
    waveform = tf.convert_to_tensor(audio, dtype=tf.float32)

    scores, embeddings, spectrogram = model(waveform)

    average_scores = tf.reduce_mean(scores, axis=0).numpy()

    top_indices = np.argsort(average_scores)[::-1][:10]

    results = []

    for index in top_indices:
        original_label = class_names.iloc[index]["display_name"]
        confidence = float(average_scores[index])

        results.append({
            "Sound": friendly_label(original_label),
            "Original AI Label": original_label,
            "Confidence": round(confidence * 100, 2)
        })

    return results

# SPEECH TO TEXT

def convert_speech_to_text(audio_bytes, speech_model):

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        ) as temp_audio:

            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name

        segments, info = speech_model.transcribe(
            temp_path,
            task="transcribe",
            beam_size=5,
            vad_filter=True
        )

        text_result = " ".join(
            segment.text.strip()
            for segment in segments
        )

        return text_result, info.language

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# USER INTERFACE

st.divider()

st.header("🎙️ Record or Upload Audio")

recorded_audio = st.audio_input(
    "Record sound using your microphone"
)

uploaded_audio = st.file_uploader(
    "Or upload an audio file",
    type=["wav", "mp3", "ogg", "flac"]

)

audio_file = recorded_audio if recorded_audio is not None else uploaded_audio

if audio_file is not None:

    audio_bytes = audio_file.getvalue()

    st.audio(audio_bytes)

    if st.button(" Analyze Audio", type="primary"):

        try:
            with st.spinner("Loading AI models..."):
                sound_model, class_names = load_sound_model()
                speech_model = load_speech_model()

            with st.spinner("Analyzing sounds..."):

                audio = prepare_audio(audio_bytes)

                sound_results = detect_sounds(
                    audio,
                    sound_model,
                    class_names
                )

            st.success("Sound analysis completed!")

            st.header("🔍 Detected Sounds")

            results_df = pd.DataFrame(sound_results)

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            st.header("🗣️ Speech Recognition")

            with st.spinner("Converting speech into text..."):

                spoken_text, detected_language = (
                    convert_speech_to_text(
                        audio_bytes,
                        speech_model
                    )
                )

            st.write("**Detected language:**", detected_language)

            if spoken_text.strip():
                st.success("Speech detected!")
                st.write("### Recognized Words")
                st.info(spoken_text)
            else:
                st.warning(
                    "No clear speech was recognized in this recording."
                )

            st.caption(
                "AI predictions are estimates. Results can be incorrect, "
                "especially for overlapping or unfamiliar sounds."
            )

        except Exception:
            import traceback
            st.error(traceback.format_exc())
    else:
        st.info(
        "Record an audio clip or upload a sound file to begin."
    )

st.divider()
st.caption("THE INVISIBLE SOUND GUARDIAN AI | Listen. Recognize. Understand.")
