"""Stand-in for the CUDA-only flash-attn 0.2.x package, so the official StreamPETR code can be
imported and run on a CPU (reference environment only; never imported by src/).

Only what StreamPETR imports is provided. The math is plain softmax attention in the dtype it
is given, with the same default scale (1 / sqrt(head_dim)) as flash-attn.
"""
