"""Kokoro text-to-speech to MP3, then Whisper to write down what the clip actually says."""

import subprocess

from worker_common import device, run

SAMPLE_RATE = 24000
WHISPER = "openai/whisper-base.en"
WHISPER_REVISION = "911407f4214e0e1d82085af863093ec0b66f9cd6"


def load(request):
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    def pinned(filename):
        # Kokoro's own loader always takes the newest files, so fetch the pinned ones here.
        return hf_hub_download(request["model"], filename, revision=request["revision"])

    kokoro = KModel(repo_id=request["model"], config=pinned("config.json"), model=pinned("kokoro-v1_0.pth"))
    voices = {item["settings"]["voice"] for item in request["items"]}
    return {
        # "a" is American English
        "voice": KPipeline(lang_code="a", repo_id=request["model"], model=kokoro.to(device()).eval()),
        "voice_files": {name: pinned(f"voices/{name}.pt") for name in voices},
        "processor": WhisperProcessor.from_pretrained(WHISPER, revision=WHISPER_REVISION),
        "whisper": WhisperForConditionalGeneration.from_pretrained(WHISPER, revision=WHISPER_REVISION)
        .to(device())
        .eval(),
    }


def ffmpeg(*args, data=None):
    import imageio_ffmpeg

    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *map(str, args)]
    return subprocess.run(command, input=data, stdout=subprocess.PIPE, check=True).stdout


def generate(model, item, destination, root):
    import numpy as np

    settings = item["settings"]
    parts = model["voice"](
        item["prompt"], voice=model["voice_files"][settings["voice"]], speed=settings["speed"]
    )
    audio = np.concatenate([np.asarray(part.audio) for part in parts])
    raw = ("-f", "f32le", "-ar", SAMPLE_RATE, "-ac", 1, "-i", "pipe:0")
    ffmpeg(*raw, "-b:a", "96k", destination, data=audio.astype("<f4").tobytes())
    return listen(model, destination)


def listen(model, path):
    """Decode the finished MP3, so the checks cover the file people will hear."""
    import numpy as np
    import torch

    raw = ffmpeg("-i", path, "-f", "f32le", "-ar", 16000, "-ac", 1, "pipe:1")
    audio = np.frombuffer(raw, dtype="<f4")
    whisper = model["whisper"]
    features = model["processor"](audio, sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad():
        tokens = whisper.generate(features.to(whisper.device, whisper.dtype))
    return {
        "duration_s": round(len(audio) / 16000, 2),
        "rms": round(float(np.sqrt(np.mean(audio**2))), 4),
        "transcript": model["processor"].batch_decode(tokens, skip_special_tokens=True)[0].strip(),
    }


if __name__ == "__main__":
    run(load, generate, packages=("kokoro", "imageio-ffmpeg"))
