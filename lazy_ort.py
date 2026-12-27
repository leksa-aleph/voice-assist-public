"""Import the native inference runtime only on first inference/capability check."""
from importlib import import_module


class _Runtime:
    def __getattr__(self, name):
        return getattr(import_module("onnxruntime"), name)


ort = _Runtime()
