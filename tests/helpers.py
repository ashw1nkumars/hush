import numpy as np

from hush import SAMPLE_RATE

RNG = np.random.default_rng(0)


def pair(n=SAMPLE_RATE, speech=0.1, noise=0.05):
    t = np.arange(n) / SAMPLE_RATE
    clean = (speech * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return clean, (clean + noise * RNG.standard_normal(n)).astype(np.float32)
