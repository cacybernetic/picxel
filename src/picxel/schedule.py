"""Rules that change during the training: learning rate and averages.

    learning rate
      ^    ______
      |   /      \\__
      |  /          \\___
      | /               \\____
      +-------------------------> epochs
       rise   slow fall
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor

from picxel.config import TrainConfig


def learning_rate_at(progress: float, settings: TrainConfig) -> float:
    """Compute the learning rate at one moment of the training.

    Args:
        progress: Number of finished epochs, with decimals.
        settings: Settings of the training.

    Returns:
        A rate that rises during the warm-up, then follows half a wave down
        to its final value.
    """
    warmup = min(settings.warmup_epochs, settings.epochs / 2)
    length = max(settings.epochs - warmup, 1e-9)
    share = min(max(progress - warmup, 0) / length, 1)
    wave = (1 + math.cos(math.pi * share)) / 2
    factor = settings.final_ratio + (1 - settings.final_ratio) * wave
    if progress < warmup:
        # The first step already learns a little.
        factor = 0.02 + 0.98 * progress / warmup
    return settings.learning_rate * factor


def average_weights(decay: float) -> Callable[[list, list, int], None]:
    """Build the rule of the moving average of the weights.

    Args:
        decay: Share of the old average that is kept at each step. The first
            steps keep less, so the average leaves the first weights quickly.

    Returns:
        Function that takes the old averages, the new weights and the number
        of steps, and changes the averages. It treats all the weights of one
        type in one call, which is faster than one call for each of them.
    """

    @torch.no_grad()
    def blend(
        old: list[Tensor], new: list[Tensor], count: Tensor | int
    ) -> None:
        """Move the averages a little towards the new weights."""
        kept = min(decay, (1 + int(count)) / (10 + int(count)))
        if old[0].is_floating_point():
            torch._foreach_lerp_(old, new, 1 - kept)
        else:
            # A counter of batches has no average, so it is only copied.
            torch._foreach_copy_(old, new)

    return blend
