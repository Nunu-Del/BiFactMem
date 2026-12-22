"""Public interface to the byte-preserved, frozen BiFactMem selector."""

from .core import construct_memory
from .records import seal_memory, validate_memory

__version__ = '0.1.0'
__all__ = ['construct_memory', 'seal_memory', 'validate_memory']
