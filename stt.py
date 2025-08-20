# stt.py
import os
import openai
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

def transcribe_whisper(wav_path: str, model: str = "whisper-1") -> str:
    """
    Upload a WAV file to OpenAI Whisper & return text.
    """
    with open(wav_path, "rb") as f:
        # OpenAI's Python SDK provides openai.Audio.transcribe
        resp = openai.Audio.transcribe(model, f)
    # resp is a dict-like with 'text' field
    text = resp.get("text") if isinstance(resp, dict) else str(resp)
    return text
