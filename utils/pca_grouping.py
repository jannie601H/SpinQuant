"""Exact contiguous partitioning of an all-pairs block similarity matrix."""

import math


def optimal_grouping(similarity, groupnum):
    """Minimize sum of within-group pairwise dissimilarities divided by group size.

    Internal intervals are half-open. Saved boundaries are the last block indices
    of non-final groups, matching rotation_group_indices and R.bin.
    """
    n = len(similarity)
    if type(groupnum) is not int or not 1 <= groupnum <= n:
        raise ValueError(f"groupnum must be between 1 and {n}")
    if any(len(row) != n for row in similarity):
        raise ValueError("Expected a square similarity matrix")
    for i, row in enumerate(similarity):
        for j, value in enumerate(row):
            if not 0 <= value <= 1 or not math.isclose(value, similarity[j][i], abs_tol=1e-7):
                raise ValueError("Similarity must be finite, symmetric and in [0, 1]")

    # Grow each interval by one column, including every pair once.
    distances = [[0.0] * (n + 1) for _ in range(n)]
    for end in range(1, n + 1):
        column = 0.0
        for start in range(end - 2, -1, -1):
            column += 1.0 - similarity[start][end - 1]
            distances[start][end] = distances[start][end - 1] + column

    def cost(start, end):
        return distances[start][end] / (end - start)

    best = [[math.inf] * (n + 1) for _ in range(groupnum + 1)]
    previous = [[None] * (n + 1) for _ in range(groupnum + 1)]
    best[0][0] = 0.0
    for g in range(1, groupnum + 1):
        for end in range(g, n + 1):
            best[g][end], previous[g][end] = min(
                (best[g - 1][start] + cost(start, end), start)
                for start in range(g - 1, end)
            )

    cuts = [n]
    for g in range(groupnum, 0, -1):
        cuts.append(previous[g][cuts[-1]])
    cuts.reverse()
    groups = []
    for start, end in zip(cuts, cuts[1:]):
        size = end - start
        pairs = size * (size - 1) // 2
        groups.append({
            "start": start, "end": end - 1, "size": size, "cost": cost(start, end),
            "mean_similarity": 1 - distances[start][end] / pairs if pairs else None,
        })
    uniform_cost = None
    if n % groupnum == 0:
        width = n // groupnum
        uniform_cost = sum(cost(start, start + width) for start in range(0, n, width))
    return {
        "grouping_method": "pca_dp", "num_blocks": n, "groupnum": groupnum,
        "boundary_convention": "split after the listed zero-based block indices",
        "group_boundaries": [cut - 1 for cut in cuts[1:-1]],
        "groups": groups, "group_sizes": [group["size"] for group in groups],
        "transition_count": groupnum - 1,
        "objective": "minimize sum over groups of sum_{i<j in group}(1-S[i,j])/group_size",
        "tie_break": "earliest last split at each DP state",
        "dp_cost": best[groupnum][n], "uniform_cost": uniform_cost,
    }
