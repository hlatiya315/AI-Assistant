from huggingface_hub import InferenceClient
import os
import sounddevice as sd
import numpy as np
import io
import soundfile as sf
from dotenv import load_dotenv

# Load .env file
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")  
HF_TTS_MODEL = "facebook/fastspeech2-en-ljspeech"

client = InferenceClient(token=HF_TOKEN)

def text_to_speech_hf(text: str):
    try:
        audio_bytes = client.text_to_speech(text, model=HF_TTS_MODEL)
        audio_data, samplerate = sf.read(io.BytesIO(audio_bytes))
        audio_array = np.array(audio_data, dtype=np.float32)
        sd.play(audio_array, samplerate)
        sd.wait()
    except Exception as e:
        print(f"[TTS Error: {e}]")
