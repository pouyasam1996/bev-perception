"""Records passed between threads are read-only, so no thread changes data another reads."""

import numpy as np


def freeze(*arrays: np.ndarray | None) -> None:
    """Make arrays read-only (in place). None is skipped."""
    for array in arrays:
        if array is not None:
            array.flags.writeable = False
