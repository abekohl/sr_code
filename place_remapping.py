"""
Place-map remapping helpers for the barcode RNN (Fang & Berens).

Feedforward spatial drive is the place row p_s for each visited site s (paper: p + s j_sx).
Weights use the outer product with p during caching (e.g. ΔJ_yx ∝ p x^T), so decoding
readouts against the encoding-time place basis remains the right way to map activity back
to stored spatial labels when only recall-time p is remapped.
"""

from __future__ import annotations

import numpy as np


def circular_shift_place_inputs(place_inputs: np.ndarray, shift_bins: int) -> np.ndarray:
    """
    Coherent global remapping: same cyclic shift along the input-neuron axis (axis=1).

    Each row p_s is a bump on N_inp units; ``np.roll(..., shift_bins, axis=1)`` moves
    every bump by the same offset on the 1D ring (interpretable as a rigid arena remapping
    in discretized position space). Use unshifted (or separately generated) p for encoding
    and a shifted map only at retrieval to mimic remapping between phases.

    Parameters
    ----------
    place_inputs : ndarray, shape (num_states, N_inp)
        Encoding-time place matrix (e.g. from ``PlaceInputs.get_inputs()``).
    shift_bins : int
        Integer roll along the input dimension; sign follows ``numpy.roll``.
    """
    p = np.asarray(place_inputs)
    if shift_bins == 0:
        return p
    return np.roll(p, int(shift_bins), axis=1)
