"""
record_and_transcribe.py
------------------------
Records 5 seconds of audio from your default microphone and sends it to your local Whisper server.

Config:
- Choose SERVER_MODE = "openai"  (OpenAI-compatible /v1/audio/transcriptions)
  or    SERVER_MODE = "whispercpp" (whisper.cpp HTTP server /inference)

Dependencies (install):
    pip install sounddevice soundfile numpy requests

Notes:
- Sampling rate is 16 kHz mono PCM, which Whisper expects.
- If you have multiple mics, set INPUT_DEVICE to an index from sounddevice.query_devices()
"""

import whisper as stt
import numpy as np
import sounddevice as sd
import soundfile as sf
import time

# ------------------ CONFIG ------------------
DURATION_SEC = 5
SAMPLE_RATE = 16000
CHANNELS = 1
OUTPUT_WAV = "speech.wav"

# Device selection: None = default. Or set to an integer index from sd.query_devices()
INPUT_DEVICE = None

GREEN = '\033[32m'
ENDC = '\033[0m'  # Resets the color to default
# --------------------------------------------


def record_to_wav(filename: str,
                  duration_s: float,
                  samplerate: int,
                  channels: int,
                  device=None):
    print(f"🎙️  Recording {duration_s} seconds of audio at {samplerate} Hz ...")
    audio = sd.rec(
        int(duration_s * samplerate),
        samplerate=samplerate,
        channels=channels,
        dtype="float32",
        device=device,
        blocking=True,
    )
    sd.wait()
    # Convert float32 [-1,1] to int16 PCM
    audio_int16 = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio_int16 * 32767.0).astype(np.int16)
    sf.write(filename, audio_int16, samplerate, subtype="PCM_16")
    print(f"💾 Saved to {filename}")


if __name__ == "__main__":
    # Uncomment to see available devices:
    # print(sd.query_devices())

    # 1) Record
    record_to_wav(OUTPUT_WAV, DURATION_SEC, SAMPLE_RATE, CHANNELS, device=INPUT_DEVICE)

    models = ["tiny", "base", "small", "medium", "turbo"]

    for model_name in models:
        start = time.time()
        print("\n--- MODEL: {} ---".format(model_name))
        model = stt.load_model(model_name)

        # load audio and pad/trim it to fit 30 seconds
        audio = stt.load_audio(OUTPUT_WAV)
        audio = stt.pad_or_trim(audio)

        # make log-Mel spectrogram and move to the same device as the model
        mel = stt.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)

        # detect the spoken language
        _, probs = model.detect_language(mel)
        print(f"Detected language: {max(probs, key=probs.get)}")

        # decode the audio
        options = stt.DecodingOptions()
        result = stt.decode(model, mel, options)
        end = time.time()

        # print the recognized text
        print(GREEN + result.text + ENDC + " (" + str(end - start) + " seconds)")
