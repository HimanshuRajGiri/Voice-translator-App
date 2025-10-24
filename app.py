import streamlit as st
import whisper
import sounddevice as sd
import numpy as np
import tempfile
import wavio
import os
import time
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

st.title("🎙️ Voice Translator App")

# User chooses 
duration_option = st.selectbox(
    "Select recording duration:",
    ("15 seconds", "30 seconds", "1 minute", "5 minutes", "10 minutes (max)")
)

# Convert selection to seconds
if duration_option == "15 seconds":
    duration = 15
elif duration_option == "30 seconds":
    duration = 30
elif duration_option == "1 minute":
    duration = 60
elif duration_option == "5 minutes":
    duration = 300
else:
    duration = 600

if st.button("Record & Transcribe"):
    st.info(f"Recording for {duration} seconds... Speak now!")
    
    fs = 16000
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    st.success("Recording finished ✅")

    # Save temporary audio file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        filename = f.name
    wavio.write(filename, audio, fs, sampwidth=2)
    st.audio(filename, format="audio/wav")

    # Load Whisper and transcribe
    st.info("Transcribing...")
    model = whisper.load_model("base")
    result = model.transcribe(filename, fp16=False)
    text = result["text"]

    # Display text instantly
    st.subheader("Transcription:")
    st.write(text)

    # Save as TXT
    txt_file = "transcription.txt"
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write(text)

    # Save as PDF
    pdf_file = "transcription.pdf"
    c = canvas.Canvas(pdf_file, pagesize=A4)
    width, height = A4
    c.setFont("Helvetica", 12)
    text_obj = c.beginText(50, height - 50)
    text_obj.textLines(text)
    c.drawText(text_obj)
    c.save()

    # Download buttons
    st.download_button("Download TXT", data=open(txt_file, "rb"), file_name="transcription.txt")
    st.download_button("Download PDF", data=open(pdf_file, "rb"), file_name="transcription.pdf")

    # Delete temp audio safely
    try:
        os.remove(filename)
    except:
        pass
