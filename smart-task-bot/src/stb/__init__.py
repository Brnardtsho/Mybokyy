"""Smart Task Bot v0.2 — a real, trainable causal-LM + retrieval + tools system.

Importing this package does NOT require torch: the PyTorch model is loaded
lazily (see stb.model / SmartTaskBot.from_checkpoint).
"""
from .tokenizer import BPETokenizer
from .knowledge import KnowledgeBase
from .bot import SmartTaskBot

__version__ = "0.2.0"
__all__ = ["BPETokenizer", "KnowledgeBase", "SmartTaskBot", "__version__"]
