"""Export inference weights that can be moved between machines."""
from copy import deepcopy

import torch


def export_checkpoint(source, destination, decoding):
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    cfg = deepcopy(checkpoint["cfg"])
    cfg["data"].update(root="data", vocab_path="results/vocab.json", eda_path="results/data_eda.png")
    cfg["train"]["out_dir"] = "results"
    model_args = {
        key: checkpoint["args"][key]
        for key in ("pe", "conv_padding", "seed")
        if key in checkpoint["args"]
    }
    portable = {
        "model": checkpoint["model"],
        "cfg": cfg,
        "args": model_args,
        "vocab_tokens": checkpoint["vocab_tokens"],
        "decoding": decoding,
    }
    if "dataset_signature" in checkpoint:
        portable["dataset_signature"] = checkpoint["dataset_signature"]
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(portable, temporary)
    temporary.replace(destination)
