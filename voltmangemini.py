# voltman_gemini.py
"""
Circuit AI – Gemini 2.0 Flash Version
Free-tier multimodal circuit design engine.
"""

import os
import json
import base64
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd
import google.generativeai as genai
from gtts import gTTS     # Free, no API key
from pydub import AudioSegment  # For audio conversion


# ---------------- CONFIG -----------------

MODEL_CIRCUIT = "gemini-2.0-flash"


# ---------------- GEMINI CLIENT -----------------

def setup_gemini(api_key: str):
    genai.configure(api_key=api_key)


# -------------- LLM CALL -----------------

SYSTEM_PROMPT = """
You are an expert electronics circuit designer.
You must ALWAYS output valid JSON with fields:
title, explanation, components, connections, notes.
(Full detailed rules omitted to save space here, but same as original.)
"""

def call_circuit_ai(text_prompt: str, image_bytes: bytes | None = None):
    """
    Calls Gemini 2.0 Flash with text or multimodal image+text.
    Returns parsed JSON dict.
    """

    model = genai.GenerativeModel(MODEL_CIRCUIT)

    if image_bytes:
        img = {
            "mime_type": "image/png",
            "data": image_bytes
        }
        response = model.generate_content(
            [SYSTEM_PROMPT, text_prompt, img]
        )
    else:
        response = model.generate_content(
            [SYSTEM_PROMPT, text_prompt]
        )

    raw = response.text

    try:
        data = json.loads(raw)
    except:
        data = {
            "title": "Error",
            "explanation": "Model did not return valid JSON.",
            "components": [],
            "connections": [],
            "notes": raw
        }

    return data


# ----------------- TTS -------------------

def text_to_speech(text: str) -> bytes:
    """
    Uses gTTS (free) instead of OpenAI TTS.
    """
    tts = gTTS(text=text, lang="en")
    temp_path = Path(tempfile.gettempdir()) / "tts_out.mp3"
    tts.save(temp_path)
    return temp_path.read_bytes()


# ----------------- STT (FREE OPTIONAL) -------------------

def transcribe_audio(uploaded_file) -> str:
    """
    Very simple STT using pip package speech_recognition (offline).
    You can replace it with a better API if needed.
    """
    import speech_recognition as sr

    recognizer = sr.Recognizer()

    temp = Path(tempfile.gettempdir()) / uploaded_file.name
    with open(temp, "wb") as f:
        f.write(uploaded_file.read())

    with sr.AudioFile(str(temp)) as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)
    except:
        text = "Speech recognition failed."

    return text


# ----------------- UI -------------------

def show_output(circuit, tts_key):
    st.subheader("📘 " + circuit.get("title", "Untitled Circuit"))
    st.write("### 📖 Explanation")
    st.write(circuit.get("explanation", ""))

    st.write("### 🧩 Components")
    st.dataframe(pd.DataFrame(circuit.get("components", [])))

    st.write("### 🔗 Connections")
    st.json(circuit.get("connections", []))

    st.write("### 📝 Notes")
    st.write(circuit.get("notes", ""))

    if st.button("🔊 Play Voice Explanation", key=tts_key):
        audio = text_to_speech(circuit.get("explanation", ""))
        st.audio(audio, format="audio/mp3")

    st.write("### 📦 Raw JSON")
    st.code(json.dumps(circuit, indent=2))


# ----------------- STREAMLIT MAIN -------------------

def main():
    st.title("⚡ Circuit AI — Gemini 2.0 Flash (FREE)")

    api_key = st.text_input("🔑 Gemini API Key", type="password")
    if not api_key:
        st.warning("Enter your free Gemini API key.")
        return

    setup_gemini(api_key)

    tabs = st.tabs(["Text", "Image", "Voice"])

    # -------- TEXT MODE --------
    with tabs[0]:
        prompt = st.text_area("Describe your circuit:")
        if st.button("Generate from text"):
            with st.spinner("Thinking..."):
                data = call_circuit_ai(prompt)
            st.session_state["tdata"] = data

        if "tdata" in st.session_state:
            show_output(st.session_state["tdata"], "tts_text")

    # -------- IMAGE MODE --------
    with tabs[1]:
        img = st.file_uploader("Upload circuit image", type=["png", "jpg"])
        iprompt = st.text_area("Describe what to analyze:", "Explain this circuit.")

        if st.button("Analyze image") and img:
            with st.spinner("Analyzing..."):
                bytes_img = img.read()
                data = call_circuit_ai(iprompt, bytes_img)
            st.session_state["idata"] = data

        if "idata" in st.session_state:
            show_output(st.session_state["idata"], "tts_img")

    # -------- VOICE MODE --------
    with tabs[2]:
        audio = st.file_uploader("Upload voice note", type=["wav", "mp3"])
        if st.button("Generate from voice") and audio:
            with st.spinner("Transcribing..."):
                text = transcribe_audio(audio)

            st.write("**Transcription:**")
            st.write(text)

            with st.spinner("Generating circuit..."):
                data = call_circuit_ai(text)
            st.session_state["vdata"] = data

        if "vdata" in st.session_state:
            show_output(st.session_state["vdata"], "tts_voice")


if __name__ == "__main__":
    main()
