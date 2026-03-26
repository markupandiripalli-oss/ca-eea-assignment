from __future__ import annotations

from abc import ABC, abstractmethod

class BaseModel(ABC):
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def train(self, data) -> None:
        """Train using encapsulated ``data`` (e.g. X_train, y_train)."""

    @abstractmethod
    def predict(self, data) -> None:
        """Populate predictions for the test split in ``data``."""

    @abstractmethod
    def data_transform(self) -> None:
        """Optional model-specific preprocessing."""

    def build(self, values=None):
        """Optional fluent config (lab extension); default no-op."""
        return self
