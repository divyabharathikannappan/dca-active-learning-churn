# partition_tree.py
import numpy as np

class PartitionNode:
    def __init__(self, indices, depth=0):
        self.indices = indices
        self.depth = depth
        self.left = None
        self.right = None
        self.split_dim = None
        self.split_val = None

    def is_leaf(self):
        return self.left is None and self.right is None


class PartitionTree:
    def __init__(self, X, max_depth=5, min_size=50):
        self.X = X
        self.max_depth = max_depth
        self.min_size = min_size
        self.root = None

    def build(self):
        self.root = self._split(np.arange(len(self.X)), depth=0)

    def _split(self, indices, depth):
        node = PartitionNode(indices, depth)

        if depth >= self.max_depth or len(indices) <= self.min_size:
            return node

        variances = np.var(self.X[indices], axis=0)
        split_dim = np.argmax(variances)
        split_val = np.median(self.X[indices][:, split_dim])

        left_mask = self.X[indices][:, split_dim] <= split_val
        right_mask = ~left_mask

        left_idx = indices[left_mask]
        right_idx = indices[right_mask]

        if len(left_idx) == 0 or len(right_idx) == 0:
            return node

        node.split_dim = split_dim
        node.split_val = split_val

        node.left = self._split(left_idx, depth + 1)
        node.right = self._split(right_idx, depth + 1)

        return node

    def get_leaf_nodes(self):
        leaves = []
        stack = [self.root]

        while stack:
            node = stack.pop()
            if node.is_leaf():
                leaves.append(node)
            else:
                stack.append(node.left)
                stack.append(node.right)

        return leaves
