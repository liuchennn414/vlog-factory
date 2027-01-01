"""Wan2.2 TI2V-5B: animate an approved keyframe."""

from worker_common import device, free_memory, log, run, staged


def load(request):
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel
    from transformers import UMT5EncoderModel

    source = {"pretrained_model_name_or_path": request["model"], "revision": request["revision"]}

    def part(cls, name, dtype):
        # One part at a time, each moved to the GPU before the next is read: together they can
        # overflow the 32 GB of RAM on the smallest L40S machine.
        loaded = cls.from_pretrained(**source, subfolder=name, torch_dtype=dtype).to(device())
        free_memory()
        log(f"{name} loaded")
        return loaded

    parts = {
        "transformer": part(WanTransformer3DModel, "transformer", torch.bfloat16),
        "vae": part(AutoencoderKLWan, "vae", torch.float32),  # Wan's VAE needs full precision
    }
    # Needed for a few seconds per clip, so it waits in RAM and leaves the GPU to the video.
    text_encoder = UMT5EncoderModel.from_pretrained(
        **source, subfolder="text_encoder", torch_dtype=torch.bfloat16
    )
    log("text_encoder loaded")
    pipe = WanImageToVideoPipeline.from_pretrained(**source, **parts, text_encoder=None)
    pipe.set_progress_bar_config(disable=True)
    return pipe, text_encoder


def encode(pipe, text_encoder, prompt, negative_prompt):
    """Turn the two prompts into the numbers the video model reads."""
    import torch

    pipe.text_encoder = text_encoder.to(device())
    with torch.no_grad():
        positive, negative = pipe.encode_prompt(
            prompt, negative_prompt, max_sequence_length=512, device=device()
        )
    pipe.text_encoder = None
    text_encoder.to("cpu")
    free_memory()
    return {"prompt_embeds": positive, "negative_prompt_embeds": negative}


def generate(model, item, destination, root):
    import torch
    from diffusers.utils import export_to_video
    from PIL import Image, ImageOps

    pipe, text_encoder = model
    settings = dict(item["settings"])
    fps = settings.pop("fps")
    with Image.open(root / item["source_key"]) as keyframe:
        first = ImageOps.fit(keyframe.convert("RGB"), (settings["width"], settings["height"]))
    frames = pipe(
        image=first,
        **encode(pipe, text_encoder, item["prompt"], settings.pop("negative_prompt")),
        generator=torch.Generator(device=device()).manual_seed(item["seed"]),
        output_type="pil",
        **settings,
    ).frames[0]
    export_to_video(frames, str(destination), fps=fps)

    # Stills for the video judge, so nothing has to decode the clip later.
    stem = item["object_key"].rsplit(".", 1)[0]
    last = len(frames) - 1
    names = ("first", "early", "middle", "late", "last")
    stills = {name: frames[round(last * part / 4)] for part, name in enumerate(names)}
    keys = {}
    for name, frame in stills.items():
        keys[name] = f"{stem}-{name}.png"
        with staged(root / keys[name]) as temporary:
            frame.save(temporary)
    return {"frames": len(frames), "duration_s": round(len(frames) / fps, 2), "stills": keys}


if __name__ == "__main__":
    run(load, generate, packages=("imageio", "imageio-ffmpeg"))
