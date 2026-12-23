"""hush: real-time speech noise suppression."""

SAMPLE_RATE = 48_000
WIN = 960
HOP = 480
N_BINS = WIN // 2 + 1
