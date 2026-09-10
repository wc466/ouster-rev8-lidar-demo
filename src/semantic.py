"""Zero-shot panoramic segmentation with CLIPSeg.

CLIPSeg is a 150M-parameter text-prompted segmenter: give it an image and a
phrase, get a heatmap of where the phrase applies. Running one image against
several phrases and taking the per-pixel argmax turns it into an
open-vocabulary segmenter whose classes are just strings -- no training, and
the class list can be edited at will.

The panorama is cut into square tiles because the model works at 352x352; the
per-tile maps are stitched back and then re-staggered into the sensor's raw
pixel layout so every label lands on exactly the lidar point it came from.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from ouster.sdk.core import destagger
from PIL import Image
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

MODEL_ID = "CIDAS/clipseg-rd64-refined"


@dataclass(frozen=True)
class SemanticClass:
    prompt: str
    traversability: float   # 1 = drive freely, 0 = never; nan = not a surface

    @property
    def is_surface(self) -> bool:
        return not np.isnan(self.traversability)


# Scores are priors for a passenger vehicle on a park road. Grass is
# deliberately mid-scale: driveable in a pinch, not where you want to be.
DEFAULT_CLASSES = [
    SemanticClass("paved road", 1.0),
    SemanticClass("gravel or dirt road", 0.9),
    SemanticClass("grass", 0.4),
    SemanticClass("rock", 0.0),
    SemanticClass("tree", 0.0),
    SemanticClass("vehicle", 0.0),
    SemanticClass("person", 0.0),
    SemanticClass("water", 0.0),
    SemanticClass("building", 0.0),
    SemanticClass("sky", float("nan")),
]


class PanoramaSegmenter:
    def __init__(self, sensor_info, classes=DEFAULT_CLASSES, tile: int = 256,
                 device: str = "cuda", fp16: bool = True) -> None:
        self.sensor_info = sensor_info
        self.classes = list(classes)
        self.tile = tile
        self.device = device
        self.fp16 = fp16 and device == "cuda"

        self.processor = CLIPSegProcessor.from_pretrained(MODEL_ID)
        model = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).to(device).eval()
        self.model = model.half() if self.fp16 else model
        self.prompts = [c.prompt for c in self.classes]

    @property
    def traversability(self) -> np.ndarray:
        return np.array([c.traversability for c in self.classes], dtype=np.float32)

    @torch.no_grad()
    def segment(self, image8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Label a destaggered (h, w, 3) uint8 panorama.

        Returns per-pixel class index and confidence, both re-staggered into
        the raw sensor layout so they index the same as RANGE and XYZ.
        """
        h, w, _ = image8.shape
        starts = list(range(0, w, self.tile))
        tiles = [Image.fromarray(image8[:, s:s + self.tile]) for s in starts]
        n_t, n_p = len(tiles), len(self.prompts)

        inputs = self.processor(
            text=[p for p in self.prompts for _ in tiles],
            images=[t for _ in self.prompts for t in tiles],
            padding=True, return_tensors="pt",
        ).to(self.device)
        if self.fp16:
            inputs["pixel_values"] = inputs["pixel_values"].half()

        logits = self.model(**inputs).logits.float()           # (P*T, 352, 352)
        logits = logits.view(n_p, n_t, *logits.shape[-2:])     # (P, T, 352, 352)
        logits = torch.nn.functional.interpolate(
            logits.permute(1, 0, 2, 3), size=(h, self.tile), mode="bilinear",
            align_corners=False,
        ).permute(1, 0, 2, 3)                                  # (P, T, h, tile)
        logits = torch.cat([logits[:, i] for i in range(n_t)], dim=-1)[:, :, :w]

        probs = torch.softmax(logits, dim=0)
        conf, cls = probs.max(dim=0)
        cls = cls.to(torch.int8).cpu().numpy()
        conf = conf.half().cpu().numpy()
        return (destagger(self.sensor_info, cls, inverse=True),
                destagger(self.sensor_info, conf, inverse=True))
