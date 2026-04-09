"""Map captured hidden states to sentence-level boundaries in the generated answer."""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase


def find_answer_token_span(
    input_ids: Tensor,
    tokenizer: PreTrainedTokenizerBase,
    answer_text: str,
) -> tuple[int, int]:
    """Find the start and end token positions of the generated answer within input_ids.

    Falls back to using the last N tokens if exact matching fails (common with
    chat-template formatting differences).

    Returns:
        (start_idx, end_idx) — inclusive start, exclusive end.
    """
    answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
    seq = input_ids.squeeze().tolist()

    # Slide window over the sequence to find the answer token span
    answer_len = len(answer_ids)
    for i in range(len(seq) - answer_len, -1, -1):
        if seq[i : i + answer_len] == answer_ids:
            return i, i + answer_len

    # Fallback: assume the answer occupies the last N tokens (after prompt)
    # Re-encode just the answer to get its approximate length
    return max(0, len(seq) - answer_len), len(seq)


def extract_answer_hidden_states(
    layer_states: dict[int, Tensor],
    input_ids: Tensor,
    tokenizer: PreTrainedTokenizerBase,
    answer_text: str,
) -> dict[int, Tensor]:
    """Slice hidden states to only the token positions corresponding to the answer.

    Args:
        layer_states: layer_index -> (1, seq_len, hidden_dim) from HiddenStateCapture.
        input_ids: (1, seq_len) token IDs of the full input.
        tokenizer: tokenizer used for encoding.
        answer_text: the generated answer string.

    Returns:
        layer_index -> (answer_len, hidden_dim) tensors.
    """
    if not answer_text.strip():
        # Empty answer — return zero-length slices
        return {
            idx: t.squeeze(0)[:0] for idx, t in layer_states.items()
        }

    start, end = find_answer_token_span(input_ids, tokenizer, answer_text)

    aligned: dict[int, Tensor] = {}
    for layer_idx, hidden in layer_states.items():
        # hidden shape: (1, seq_len, hidden_dim)
        aligned[layer_idx] = hidden.squeeze(0)[start:end]  # (answer_len, hidden_dim)

    return aligned


def mean_pool_answer(aligned_states: dict[int, Tensor]) -> dict[int, Tensor]:
    """Mean-pool answer token hidden states into a single vector per layer.

    Args:
        aligned_states: layer_index -> (answer_len, hidden_dim).

    Returns:
        layer_index -> (hidden_dim,) mean-pooled vector.
    """
    pooled: dict[int, Tensor] = {}
    for layer_idx, t in aligned_states.items():
        if t.shape[0] == 0:
            pooled[layer_idx] = torch.zeros(t.shape[-1])
        else:
            pooled[layer_idx] = t.mean(dim=0)
    return pooled
