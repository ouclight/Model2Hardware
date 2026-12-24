"""Logical comparison model for the fixed single-group CUDA Top-K path."""

FORMULA_VERSION = "m2-resource-20-decode-counts"


def selection_counts(experts: int, k: int) -> dict[str, int | None]:
    """Count packed-key ranking separately from equality and control predicates."""
    if type(experts) is not int or type(k) is not int or (experts, k) != (896, 16):
        raise ValueError("requires the audited 896/16 specialization")
    lanes = 32
    workers = (experts + lanes * 8 - 1) // (lanes * 8)
    merge_width = workers * k // lanes
    # Six bitonic passes of four compare-exchanges for eight entries per lane.
    worker_sort = workers * lanes * 6 * 4
    merge_sort = lanes * (merge_width - 1)
    reductions = (workers + 1) * k
    packed_max_equivalents = reductions * (lanes - 1)
    return dict(
        worker_warps=workers,
        merge_warps=1,
        padding_candidates=workers * lanes * 8 - experts,
        worker_sort_comparisons=worker_sort,
        merge_sort_comparisons=merge_sort,
        warp_max_calls=reductions,
        logical_max_comparisons=packed_max_equivalents,
        conditional_order_comparisons=worker_sort + merge_sort + packed_max_equivalents,
        lane_update_equalities=(workers + 1) * (k - 1) * lanes,
        sm100_plus_u32_redux_calls=2 * reductions,
        sm100_plus_high_word_equalities=reductions * lanes,
        physical_comparisons=None,
    )
