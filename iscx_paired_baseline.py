"""A group-relative control variate for paired Securitas rollouts."""

import torch


def paired_shrinkage_advantage(costs):
    pairs = costs.detach().reshape(-1, 2)
    other_rollout = pairs.flip(dims=(1,))
    groups = len(pairs)
    if groups < 3:
        return (pairs - other_rollout).reshape_as(costs)

    group_means = pairs.mean(dim=1)
    within = (pairs[:, 0] - pairs[:, 1]).square() / 2
    # Exclude both outcomes of the current trace from the pooled estimates.
    other_mean = (group_means.sum() - group_means) / (groups - 1)
    other_within = ((within.sum() - within) / (groups - 1)).clamp_min(0)
    mean_squares = group_means.square()
    other_mean_variance = (
        mean_squares.sum() - mean_squares - (groups - 1) * other_mean.square()
    ) / (groups - 2)
    between = (other_mean_variance - other_within / 2).clamp_min(0)
    denominator = (between + other_within).clamp_min(torch.finfo(pairs.dtype).eps)
    local_weight = (between / denominator).unsqueeze(1)
    baseline = local_weight * other_rollout + (1 - local_weight) * other_mean.unsqueeze(1)
    return (pairs - baseline).reshape_as(costs)
