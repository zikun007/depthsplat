from collections.abc import Callable
from typing import cast

from torch import Tensor

Tree = dict[str, "Tree"] | Tensor


def collate(trees: list[Tree], merge_fn: Callable[[list[Tensor]], Tensor]) -> Tree:
    """Merge nested dictionaries of tensors."""
    if isinstance(trees[0], Tensor):
        return merge_fn(cast(list[Tensor], trees))
    tree_dicts = cast(list[dict[str, Tree]], trees)
    return {key: collate([tree[key] for tree in tree_dicts], merge_fn) for key in tree_dicts[0]}
