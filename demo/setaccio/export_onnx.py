"""Export the pinned Setaccio checkpoint for the browser demo (CPU only)."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "enricollen/setaccio-reranker-base"
MODEL_REVISION = "f329ce509041fc27017e16601e2e413c281a747d"


class ScoringGraph(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Model directory served by the Space")
    parser.add_argument("--local-checkpoint", type=Path, help="Local copy of the pinned checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = str(args.local_checkpoint or MODEL_ID)
    options = {"local_files_only": True} if args.local_checkpoint else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, attn_implementation="eager", dtype=torch.float32, **options
    ).eval()
    graph = ScoringGraph(model).eval()
    inputs = tokenizer("Quanto è alto il Monte Rosa?", "La Punta Dufour raggiunge i 4.634 metri.", return_tensors="pt")
    out = args.out / "onnx" / "model_quantized.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        fp32 = str(Path(tmp) / "model.onnx")
        torch.onnx.export(
            graph, (inputs.input_ids, inputs.attention_mask), fp32,
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "tokens"},
                          "attention_mask": {0: "batch", 1: "tokens"}, "logits": {0: "batch"}},
            opset_version=18, dynamo=False,
        )
        quantize_dynamic(fp32, str(out), op_types_to_quantize=["MatMul", "Gather"], weight_type=QuantType.QInt8)
    tokenizer.save_pretrained(args.out)
    model.config.save_pretrained(args.out)
    print(f"{out}: {out.stat().st_size / 10**6:.1f} MB")


if __name__ == "__main__":
    main()
