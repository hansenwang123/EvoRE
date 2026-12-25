"""evore: self-evolving prompt and memory for relation extraction.

Three agents (Extractor, Verifier, Reflector). The base model is never fine-tuned: training rewrites the
Extractor's instruction and adds cases to its memory.
"""

__version__ = "0.1.0"
