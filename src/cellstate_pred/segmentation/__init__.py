"""Segmentation package: segmenter protocol and registry."""

from .base import SegmentationResult, Segmenter
from .registry import create_segmenter

__all__ = ["SegmentationResult", "Segmenter", "create_segmenter"]
