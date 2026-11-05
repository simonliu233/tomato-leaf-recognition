"""Checkpoint-described image preprocessing for training and evaluation."""

from PIL import Image
from torchvision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ResizeWithPadding:
    """Fit the entire leaf image into a square without changing its aspect ratio."""
    def __init__(self, size, fill=(124, 116, 104)):
        self.size, self.fill = size, tuple(fill)

    def __call__(self, image):
        width, height = image.size
        scale = self.size / max(width, height)
        resized = image.resize((max(1, round(width*scale)), max(1, round(height*scale))),
                               Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(resized, ((self.size-resized.width)//2, (self.size-resized.height)//2))
        return canvas


def inference_transform(size, representation, mean=MEAN, std=STD, preprocessing="resize"):
    if preprocessing not in {"resize", "letterbox"}:
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    spatial = (ResizeWithPadding(size, [round(v*255) for v in mean]) if preprocessing == "letterbox"
               else T.Resize((size, size), antialias=True))
    operations = [T.Grayscale(num_output_channels=3)] if representation == "grayscale" else []
    return T.Compose(operations + [spatial, T.ToTensor(), T.Normalize(mean, std)])
