from __future__ import annotations

from typing import Any


def create_encoder(name: str, params: dict[str, Any]):
    name = name.lower()
    if name in ("openphenom", "open-phenom", "openphenom_mae"):
        from .openphenom import OpenPhenomEncoder

        return OpenPhenomEncoder(params)
    if name in ("hf", "hf_pipeline"):
        from .hf_pipeline import HFPipelineEncoder

        return HFPipelineEncoder(params)
    raise ValueError(f"Unknown encoder '{name}'")
