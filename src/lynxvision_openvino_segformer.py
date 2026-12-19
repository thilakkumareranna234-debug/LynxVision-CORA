
import torch
import numpy as np
import openvino as ov

from pathlib import Path
from types import SimpleNamespace
from transformers import AutoConfig

MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"

class OpenVINOSegFormer(torch.nn.Module):

    def __init__(self):

        super().__init__()

        print("Loading OpenVINO CPU SegFormer...")

        self.config = AutoConfig.from_pretrained(MODEL)

        self.core = ov.Core()

        self.compiled = self.core.compile_model(
            str(Path(
                "models/openvino_segformer_v17/"
                "segformer.xml"
            )),
            "CPU",
            {"PERFORMANCE_HINT": "LATENCY"}
        )

        self.input_shape = tuple(
            self.compiled.input(0).shape
        )

        self.output = self.compiled.output(0)

        print("SegFormer device: INTEL CPU")
        print("SegFormer input shape:", self.input_shape)

    def forward(self, pixel_values, **kwargs):

        x = pixel_values.detach().cpu().numpy()

        if tuple(x.shape) != self.input_shape:
            raise RuntimeError(
                f"Unexpected SegFormer input: {x.shape}"
            )

        result = self.compiled([x])[self.output]

        logits = torch.from_numpy(
            np.array(
                result,
                dtype=np.float32,
                copy=True
            )
        )

        return SimpleNamespace(logits=logits)
