from abc import ABC
from ..utils.snippet import InitializerSnippet

from abc import abstractmethod
from typing import Optional


class Initializer(ABC):
    """Base class for all initializers"""
    @abstractmethod
    def get_snippet(self) -> InitializerSnippet:
        """Gets PyGeNN implementation of initializer"""
        pass

    def get_scaled(self, scale: float) -> Optional["Initializer"]:
        """Gets a copy of this initializer with all values scaled,
        or None if this initializer can't be scaled"""
        return None
