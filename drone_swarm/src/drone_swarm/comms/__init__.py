"""Communication-aware RF propagation and wall-attenuation modeling."""

from __future__ import annotations

from .rf_propagation import LinkQuality, RfChannelModel, segment_intersects_aabb

__all__ = ["LinkQuality", "RfChannelModel", "segment_intersects_aabb"]
