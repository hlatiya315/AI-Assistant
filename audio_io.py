# audio_io.py
import sounddevice as sd
import soundfile as sf
import numpy as np
import os

def record_wav(out_path: str, duration: float = 5.0, samplerate: int = 16000, channels: int = 1):
    """
    Record from default input device and write a WAV file.
    duration: seconds to record (you can also implement VAD / a push-to-talk)
    """
    print(f"[audio_io] Recording {duration}s → {out_path}")
    data = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=channels, dtype='int16')
    sd.wait()
    # soundfile expects float or int; we recorded int16
    sf.write(out_path, data, samplerate)
    return out_path

def play_wav(path: str):
    """
    Plays a WAV file (blocking).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data, sr = sf.read(path, dtype='float32')
    sd.play(data, sr)
    sd.wait()
