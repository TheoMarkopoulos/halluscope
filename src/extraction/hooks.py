"""PyTorch forward hooks to capture hidden states from transformer layers."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


class HiddenStateCapture:
    """Registers forward hooks on a transformer model to capture hidden states
    at every Nth layer (determined by layer_stride)."""

    def __init__(self, model: nn.Module, layer_stride: int = 4) -> None:
        self.model = model
        self.layer_stride = layer_stride
        self._captured: dict[int, Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHook] = []
        self._target_layers = self._find_target_layers()

    def _find_target_layers(self) -> list[tuple[int, nn.Module]]:
        """Identify decoder layers in the model and select every Nth one."""
        layers: list[tuple[int, nn.Module]] = []

        # Common attribute names for transformer layer lists
        layer_list: nn.ModuleList | None = None
        for attr in ("model.layers", "transformer.h", "gpt_neox.layers"):
            parts = attr.split(".")
            obj = self.model
            try:
                for p in parts:
                    obj = getattr(obj, p)
                layer_list = obj
                break
            except AttributeError:
                continue

        if layer_list is None:
            raise ValueError(
                "Could not locate transformer layer list. "
                "Supported architectures: LlamaForCausalLM, GPT2, GPTNeoX."
            )

        total = len(layer_list)
        for idx in range(0, total, self.layer_stride):
            layers.append((idx, layer_list[idx]))

        return layers

    @property
    def captured_layer_indices(self) -> list[int]:
        return [idx for idx, _ in self._target_layers]

    def register(self) -> None:
        """Attach forward hooks to the selected layers."""
        self.remove()
        self._captured.clear()

        for layer_idx, layer_module in self._target_layers:

            def _hook(
                _module: nn.Module,
                _input: Any,
                output: Any,
                idx: int = layer_idx,
            ) -> None:
                # output is typically a tuple; first element is the hidden state tensor
                if isinstance(output, tuple):
                    hidden = output[0]
                else:
                    hidden = output
                self._captured[idx] = hidden.detach().cpu()

            handle = layer_module.register_forward_hook(_hook)
            self._handles.append(handle)

    def remove(self) -> None:
        """Remove all registered hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def collect(self) -> dict[int, Tensor]:
        """Return captured hidden states and clear the buffer.

        Returns:
            Mapping of layer_index -> hidden state tensor (batch, seq_len, hidden_dim).
        """
        result = dict(self._captured)
        self._captured.clear()
        return result
