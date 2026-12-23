# hush

Real-time speech noise suppression trained from scratch on a laptop, running live on your
microphone in the browser.

Status: under construction. A small causal network works on 10 ms frames of 48 kHz audio and
runs through a hand-written Rust inference engine (native CLI and WebAssembly).

Data: the noisy speech database of Valentini-Botinhao et al., University of Edinburgh
DataShare, licensed CC BY 4.0.

License: MIT.
