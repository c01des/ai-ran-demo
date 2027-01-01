"""
Write the two trained models as plain tables: models/light_models.npz

    python training/export_light_models.py

Run it again after each training. webapp/light_models.py reads the file.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.models import Models


def main() -> None:
    models = Models()
    weights = {name: tensor.numpy() for name, tensor in models._ppo.policy.state_dict().items()}
    arrays = {}
    for i, layer in enumerate(("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")):
        arrays[f"ppo_w{i}"], arrays[f"ppo_b{i}"] = weights[f"{layer}.weight"], weights[f"{layer}.bias"]

    trees = models._forest._trees
    size = (len(trees), max(tree.node_count for tree, _ in trees))
    inputs, limits = np.full(size, -1, dtype=np.int8), np.zeros(size)
    children, depths = np.zeros((*size, 2), dtype=np.int16), np.zeros(size)
    for i, (tree, depth_of_node) in enumerate(trees):
        n = tree.node_count
        inputs[i, :n] = np.maximum(tree.feature, -1)  # scikit-learn writes -2 at the end of a path
        limits[i, :n] = tree.threshold
        children[i, :n, 0], children[i, :n, 1] = tree.children_left, tree.children_right
        depths[i, :n] = depth_of_node
    arrays.update(
        tree_input=inputs, tree_limit=limits, tree_children=children, tree_depth=depths,
        forest_numbers=np.array([models._forest._offset, models._forest._denominator]),
    )
    target = ROOT / "models" / "light_models.npz"
    np.savez_compressed(target, **arrays)
    print(f"{target.name}: {target.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
