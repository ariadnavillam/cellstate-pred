from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class ChannelSchema:
    """Simple channel schema mapping canonical roles to raw channel names.

    Example config structure expected by this class:

    channels:
      schema:
        brightfield: ch03
        nuclei: ch02
        fluorescence: [ch01]
      encoder_order: [nuclei, brightfield, fluorescence]
      missing_policy: zero_fill
    """

    schema: Dict[str, Sequence[str]]
    encoder_order: List[str]
    missing_policy: str = "zero_fill"

    def resolve_channels(self) -> List[str]:
        """Return a flattened list of channel names in encoder order."""
        out: List[str] = []
        for role in self.encoder_order:
            val = self.schema.get(role)
            if val is None:
                continue
            if isinstance(val, str):
                out.append(val)
            else:
                out.extend(list(val))
        return out
