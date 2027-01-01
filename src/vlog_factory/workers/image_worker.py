"""Sana text-to-image."""

from worker_common import device, run


def load(request):
    import torch
    from diffusers import SanaPipeline

    pipe = SanaPipeline.from_pretrained(
        request["model"], revision=request["revision"], variant="fp16", torch_dtype=torch.float16
    ).to(device())
    # Sana needs bf16 for these two parts: in fp16 they produce black images.
    pipe.text_encoder.to(torch.bfloat16)
    pipe.vae.to(torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def bar_height(rows):
    """How many rows at the start of `rows` are a flat black bar, or 0 if they are part of the scene."""
    dark = 0
    while dark < len(rows) * 0.12 and rows[dark] < 24:
        dark += 1
    # A bar ends suddenly. A dark sky or floor fades, or is taller than any bar.
    ends = len(rows) * 0.12 > dark and rows[dark + 4] > 60
    return dark + 1 if dark >= 4 and ends and max(rows[: dark - 2]) < 12 else 0


def remove_bars(image):
    """The model sometimes adds cinema-style black bars. Cut them off and fill the frame again."""
    import numpy as np
    from PIL import ImageOps

    brightest = np.percentile(np.asarray(image.convert("L")), 98, axis=1).tolist()
    top, bottom = bar_height(brightest), bar_height(brightest[::-1])
    if top or bottom:
        size = image.size
        image = ImageOps.fit(image.crop((0, top, size[0], size[1] - bottom)), size)
    return image, {"bars_removed": [top, bottom]}


def generate(pipe, item, destination, root):
    import torch

    generator = torch.Generator(device=device()).manual_seed(item["seed"])
    # Sana renders at its nearest trained shape, then resizes to the requested width and height.
    image = pipe(prompt=item["prompt"], generator=generator, **item["settings"]).images[0]
    image, checks = remove_bars(image)
    image.save(destination)
    return checks


if __name__ == "__main__":
    run(load, generate)
