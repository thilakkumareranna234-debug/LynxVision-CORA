
import torch
import numpy as np
import openvino as ov

from pathlib import Path
from types import SimpleNamespace
from transformers import AutoImageProcessor

MODEL = (
    "depth-anything/"
    "Depth-Anything-V2-Metric-Outdoor-Small-hf"
)

class OpenVINODepth:

    def __init__(self):

        print("Loading OpenVINO GPU depth model...")

        self.processor = (
            AutoImageProcessor.from_pretrained(MODEL)
        )

        self.core = ov.Core()

        self.compiled = self.core.compile_model(
            str(Path(
                "models/openvino_depth_v16/"
                "depth_anything_v2.xml"
            )),
            "GPU",
            {"PERFORMANCE_HINT": "LATENCY"}
        )

        self.input_shape = tuple(
            self.compiled.input(0).shape
        )

        self.output = self.compiled.output(0)

        print("Depth inference device: INTEL GPU")
        print("Input shape:", self.input_shape)

    def __call__(self, image):

        image = image.convert("RGB")

        x = self.processor(
            images=image,
            return_tensors="pt"
        )["pixel_values"]

        if tuple(x.shape) != self.input_shape:
            raise RuntimeError(
                f"Unexpected input shape: {x.shape}"
            )

        result = self.compiled(
            [x.numpy()]
        )[self.output]

        prediction = torch.from_numpy(
            np.array(result, dtype=np.float32, copy=True)
        )

        outputs = SimpleNamespace(
            predicted_depth=prediction
        )

        depth = self.processor.post_process_depth_estimation(
            outputs,
            [(image.height, image.width)]
        )[0]["predicted_depth"]

        return {"predicted_depth": depth}
