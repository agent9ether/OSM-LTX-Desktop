"""OSM Desktop: GGUF-quantized LTX transformers.

A ``.gguf`` transformer is converted once (``pack.py``) into a ``.osm.safetensors`` file that the stock
ltx-core loader can stream: quantized block weights keep their GGUF bytes as ``U8`` tensors and a header
entry records each one's quant type. ``policy.py`` swaps those layers for :class:`GGUFLinear`, which
dequantizes its weight on the fly in ``forward``.
"""
