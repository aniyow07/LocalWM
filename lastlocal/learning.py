"""What the training of both networks has in common."""

import math

import torch


def make_optimizer(parameters, rate, device):
    return torch.optim.AdamW(
        parameters, lr=rate, betas=(0.9, 0.99), weight_decay=0.0, fused=device == "cuda"
    )


def learning_rate(step, steps, most, warmup, least):
    """Rises to `most` over the first `warmup` steps, and falls along a cosine to `least * most`."""
    rising = min(1, (step + 1) / warmup)
    falling = 0.5 * (1 + math.cos(math.pi * step / steps))
    return most * rising * (least + (1 - least) * falling)


def descend(optimizer, loss, parameters, rate):
    """One step of training."""
    for group in optimizer.param_groups:
        group["lr"] = rate
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def follow(averages, parameters, step, most):
    """Moves the running averages of the parameters, which are steadier than the last step.
    most: how much of the average stays, less at first"""
    stays = min(most, (1 + step) / (10 + step))
    torch._foreach_lerp_(averages, parameters, 1 - stays)
