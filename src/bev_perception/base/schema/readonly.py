"""Records are read-only, so no code changes data another part still reads."""

import numpy as np


def freeze(*arrays: np.ndarray | None) -> None:
    """Make arrays read-only (in place). None is skipped."""
    for array in arrays:
        if array is not None:
            array.flags.writeable = False
