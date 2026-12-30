# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import logging
import os
from typing import Any

import torch

import torch_3fs

logger = logging.getLogger(__name__)

try:  # Optional dependency: keep zero hard dependency on deepspeed.
    from deepspeed.runtime.checkpoint_engine.checkpoint_engine import (
        CheckpointEngine as _CheckpointEngineBase,
    )
except Exception:  # pragma: no cover - exercised in no-deepspeed environments
    _CheckpointEngineBase = object  # type: ignore[assignment,misc]

_HAS_DEEPSPEED_BASE = _CheckpointEngineBase is not object


def _base_makedirs_default() -> bool:
    if not _HAS_DEEPSPEED_BASE:
        return True
    try:
        default = inspect.signature(_CheckpointEngineBase.makedirs).parameters[
            "exist_ok"
        ].default
        if isinstance(default, bool):
            return default
    except Exception:
        pass
    return True


_MAKEDIRS_DEFAULT = _base_makedirs_default()


class ThreeFsCheckpointEngine(_CheckpointEngineBase):  # type: ignore[misc,valid-type]
    """Drop-in replacement for DeepSpeed ``TorchCheckpointEngine`` over torch-3fs."""

    def __init__(
        self,
        config_params: Any = None,
        *,
        engine_config: Any = None,
        weights_only: bool = False,
    ) -> None:
        if _HAS_DEEPSPEED_BASE:
            try:
                super().__init__(config_params)
            except TypeError:
                super().__init__()
        self.name = "torch_3fs"
        self.config_params = config_params
        self.engine_config = engine_config
        self.weights_only = weights_only

    @staticmethod
    def _tag_value(tag: Any) -> Any:
        return getattr(tag, "tag", tag)

    def create(self, tag: Any) -> None:
        logger.info("ThreeFsCheckpointEngine: creating checkpoint tag=%s", self._tag_value(tag))
        return None

    def makedirs(self, path: Any, exist_ok: bool = _MAKEDIRS_DEFAULT) -> None:
        os.makedirs(path, exist_ok=exist_ok)

    def save(self, state_dict: Any, path: str) -> None:
        parent = os.path.dirname(os.fspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with torch_3fs.open(path, "wb", config=self.engine_config) as stream:
            torch.save(state_dict, stream)
        return None

    def load(self, path: str, map_location: Any = None) -> Any:
        with torch_3fs.open(path, "rb", config=self.engine_config) as stream:
            return torch.load(
                stream,
                map_location=map_location,
                weights_only=self.weights_only,
            )

    def commit(self, tag: Any) -> bool:
        logger.info("ThreeFsCheckpointEngine: committed checkpoint tag=%s", self._tag_value(tag))
        return True


__all__ = ["ThreeFsCheckpointEngine"]
