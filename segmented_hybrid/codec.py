"""File-based Python API for the segmented hybrid codec."""
from .decode import SegmentedHybridDecoder
from .encode import SegmentedHybridEncoder


class SegmentedHybridCodec(SegmentedHybridEncoder, SegmentedHybridDecoder):
    """Encode and decode SHC files with one lazily loaded set of models."""
