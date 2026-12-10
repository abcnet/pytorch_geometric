from typing import Optional

import torch
from torch import Tensor

from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_undirected


def _average_rank(x: Tensor) -> Tensor:
    # Ranks the values of each column of `x`, averaging the ranks of ties:
    xt = x.t().contiguous()
    sorted_xt = xt.sort(dim=1).values
    left = torch.searchsorted(sorted_xt, xt, right=False)
    right = torch.searchsorted(sorted_xt, xt, right=True)
    return ((left + right + 1).to(x.dtype) / 2).t()


class FeatureCorrelationGraph(BaseTransform):
    r"""Builds a graph between the features (columns) of a
    :obj:`[num_samples, num_features]` matrix from their pairwise
    correlations, and attaches it to :class:`~torch_geometric.data.Data`
    objects whose nodes are these features.

    This is useful for tabular data without a known graph, *e.g.*, gene
    expression or DNA methylation data, where each sample becomes one graph
    with one node per feature, and all samples share the same topology.

    The graph is computed once by :meth:`fit`. Fit it on training samples
    only, so that no information from validation or test samples enters the
    graph. :meth:`forward` then attaches the fitted graph to each
    :class:`~torch_geometric.data.Data` object without refitting.

    Two features :math:`i \neq j` are candidate partners when their score
    :math:`s_{ij}` passes the selection rule, where :math:`s_{ij} = |r_{ij}|`
    if :obj:`absolute=True` and :math:`s_{ij} = r_{ij}` otherwise, and
    :math:`r_{ij}` is the Pearson or Spearman correlation:

    * :obj:`threshold`: keep pairs with :math:`s_{ij} \geq` :obj:`threshold`.
    * :obj:`k`: each feature keeps at most its :obj:`k` partners with the
      highest score (among the pairs that pass :obj:`threshold`, if given).

    The selected pairs are then made undirected. As a consequence, a node can
    end up with more than :obj:`k` neighbors: :obj:`k` bounds the partners a
    node *selects*, not its final degree. Each edge stores the signed
    correlation :math:`r_{ij}` in :obj:`edge_weight`, also when
    :obj:`absolute=True`.

    Features that are constant across the fitted samples have no defined
    correlation and stay isolated. Inputs must not contain :obj:`NaN`
    values; impute missing values first (with statistics fitted on the
    training samples).

    .. note::

        :meth:`fit` builds the dense
        :obj:`[num_features, num_features]` correlation matrix, so its memory
        grows quadratically with the number of features. Ties in the
        :obj:`k` selection are broken arbitrarily.

    .. code-block:: python

        transform = FeatureCorrelationGraph(threshold=0.5, k=10)
        transform.fit(x_train)  # [num_train_samples, num_features]

        # One graph per sample, all sharing the fitted topology:
        data_list = [transform(Data(x=x.view(-1, 1))) for x in x_test]

    Args:
        method (str, optional): The correlation, either :obj:`"pearson"` or
            :obj:`"spearman"` (Pearson correlation of average ranks).
            (default: :obj:`"pearson"`)
        threshold (float, optional): The minimum score of an edge.
            (default: :obj:`None`)
        k (int, optional): The maximum number of partners each feature
            selects before the graph is made undirected.
            (default: :obj:`None`)
        absolute (bool, optional): If set to :obj:`True`, selects pairs by
            absolute correlation, so that strong negative correlations are
            kept as well. (default: :obj:`True`)
    """
    def __init__(
        self,
        method: str = 'pearson',
        threshold: Optional[float] = None,
        k: Optional[int] = None,
        absolute: bool = True,
    ) -> None:
        if method not in {'pearson', 'spearman'}:
            raise ValueError(f"'method' must be 'pearson' or 'spearman' "
                             f"(got '{method}')")
        if threshold is None and k is None:
            raise ValueError("At least one of 'threshold' and 'k' must be "
                             "given")
        if k is not None and k < 1:
            raise ValueError(f"'k' must be a positive integer (got {k})")

        self.method = method
        self.threshold = threshold
        self.k = k
        self.absolute = absolute

        self.edge_index: Optional[Tensor] = None
        self.edge_weight: Optional[Tensor] = None
        self.num_features: Optional[int] = None

    def fit(self, x: Tensor) -> 'FeatureCorrelationGraph':
        r"""Computes the graph from the samples in :obj:`x`.

        Args:
            x (torch.Tensor): The floating-point feature matrix of shape
                :obj:`[num_samples, num_features]`, *e.g.*, the training
                samples only.
        """
        if x.dim() != 2:
            raise ValueError(f"'x' must be two-dimensional with shape "
                             f"[num_samples, num_features] (got shape "
                             f"{tuple(x.size())})")
        if not x.is_floating_point():
            raise ValueError("'x' must be a floating-point tensor")
        if x.size(0) < 2:
            raise ValueError("At least two samples are needed to compute "
                             "correlations")
        if torch.isnan(x).any():
            raise ValueError("'x' contains NaN values. Please impute them "
                             "before fitting.")

        num_features = x.size(1)
        if self.method == 'spearman':
            x = _average_rank(x)

        # Correlation matrix via normalized, centered columns:
        constant = (x == x[0]).all(dim=0)
        xc = x - x.mean(dim=0, keepdim=True)
        norm = xc.norm(dim=0, keepdim=True)
        xc = xc / torch.where(constant, torch.ones_like(norm), norm)
        corr = (xc.t() @ xc).clamp(-1.0, 1.0)

        # Mark pairs that cannot become edges with a score of `-inf`:
        score = corr.abs() if self.absolute else corr.clone()
        score.fill_diagonal_(float('-inf'))
        score[constant, :] = float('-inf')
        score[:, constant] = float('-inf')
        if self.threshold is not None:
            score[score < self.threshold] = float('-inf')

        if self.k is not None and num_features > 1:
            k = min(self.k, num_features - 1)
            value, col = score.topk(k, dim=1)
            keep = value.flatten() > float('-inf')
            row = torch.arange(num_features, device=x.device)
            row = row.repeat_interleave(k)[keep]
            col = col.flatten()[keep]
        else:
            row, col = (score > float('-inf')).nonzero().t()

        edge_index = torch.stack([row, col], dim=0)
        edge_index = to_undirected(edge_index, num_nodes=num_features)

        self.edge_index = edge_index
        self.edge_weight = corr[edge_index[0], edge_index[1]]
        self.num_features = num_features
        return self

    def forward(self, data: Data) -> Data:
        if self.edge_index is None or self.edge_weight is None:
            raise RuntimeError(f"'{self.__class__.__name__}' is not fitted "
                               f"yet. Please call 'fit()' first.")
        if data.num_nodes != self.num_features:
            raise ValueError(f"The graph was fitted on {self.num_features} "
                             f"features, but the data has {data.num_nodes} "
                             f"nodes")

        device = data.x.device if data.x is not None else None
        data.edge_index = self.edge_index.to(device)
        data.edge_weight = self.edge_weight.to(device)
        return data

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(method={self.method}, '
                f'threshold={self.threshold}, k={self.k}, '
                f'absolute={self.absolute})')
