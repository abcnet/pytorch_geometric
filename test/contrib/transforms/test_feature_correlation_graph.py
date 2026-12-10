import pytest
import torch

from torch_geometric.contrib.transforms import FeatureCorrelationGraph
from torch_geometric.data import Data
from torch_geometric.testing import withPackage


def toy_features(num_samples: int = 50) -> torch.Tensor:
    # Feature 1 follows feature 0, feature 2 mirrors it, feature 3 is
    # independent and feature 4 is constant:
    torch.manual_seed(12345)
    base = torch.randn(num_samples)
    return torch.stack([
        base,
        base + 0.05 * torch.randn(num_samples),
        -base,
        torch.randn(num_samples),
        torch.full((num_samples, ), 3.0),
    ], dim=1)


def edge_set(edge_index: torch.Tensor) -> set:
    return set(map(tuple, edge_index.t().tolist()))


def test_feature_correlation_graph_threshold():
    x = toy_features()

    transform = FeatureCorrelationGraph(threshold=0.9).fit(x)
    assert str(transform) == ('FeatureCorrelationGraph(method=pearson, '
                              'threshold=0.9, k=None, absolute=True)')
    assert edge_set(transform.edge_index) == {(0, 1), (1, 0), (0, 2), (2, 0),
                                              (1, 2), (2, 1)}
    assert transform.num_features == 5

    # Edge weights are the signed correlations:
    corr = torch.corrcoef(x.t())
    row, col = transform.edge_index
    assert torch.allclose(transform.edge_weight, corr[row, col], atol=1e-6)
    assert bool((transform.edge_weight[(row == 0) & (col == 2)] < 0).all())

    # Without `absolute`, the negative correlations are dropped:
    transform = FeatureCorrelationGraph(threshold=0.9, absolute=False).fit(x)
    assert edge_set(transform.edge_index) == {(0, 1), (1, 0)}


def test_feature_correlation_graph_all_pairs():
    torch.manual_seed(12345)
    x = torch.randn(30, 6, dtype=torch.float64)

    # A threshold of zero keeps every pair of distinct features:
    transform = FeatureCorrelationGraph(threshold=0.0).fit(x)
    assert transform.edge_index.size(1) == 6 * 5
    row, col = transform.edge_index
    assert bool((row != col).all())
    corr = torch.corrcoef(x.t())
    assert torch.allclose(transform.edge_weight, corr[row, col])


def test_feature_correlation_graph_top_k():
    torch.manual_seed(12345)
    x = torch.randn(40, 8)
    corr = torch.corrcoef(x.t()).abs().fill_diagonal_(-1.0)

    transform = FeatureCorrelationGraph(k=2).fit(x)

    # Each feature selects its two strongest partners, and the selected pairs
    # are made undirected:
    partners = corr.topk(2, dim=1).indices
    expected = set()
    for i in range(8):
        for j in partners[i].tolist():
            expected |= {(i, j), (j, i)}
    assert edge_set(transform.edge_index) == expected

    # The final degree may exceed `k`, but every node keeps at least `k`:
    degree = torch.bincount(transform.edge_index[0], minlength=8)
    assert bool((degree >= 2).all())

    # A threshold on top of `k` removes the weaker partners:
    transform = FeatureCorrelationGraph(threshold=1.1, k=2).fit(x)
    assert transform.edge_index.size(1) == 0

    # `k` larger than the number of other features keeps all of them:
    transform = FeatureCorrelationGraph(k=100).fit(x)
    assert transform.edge_index.size(1) == 8 * 7


def test_feature_correlation_graph_constant_feature():
    x = toy_features()

    transform = FeatureCorrelationGraph(threshold=0.0).fit(x)
    assert 4 not in transform.edge_index.flatten().tolist()

    transform = FeatureCorrelationGraph(k=1).fit(x)
    assert 4 not in transform.edge_index.flatten().tolist()


@withPackage('scipy')
def test_feature_correlation_graph_spearman():
    from scipy.stats import spearmanr

    torch.manual_seed(12345)
    x = torch.randint(0, 5, (40, 6)).to(torch.float64)  # Many ties.

    transform = FeatureCorrelationGraph('spearman', threshold=-1.0)
    transform.fit(x)
    expected = torch.from_numpy(spearmanr(x.numpy()).statistic)
    row, col = transform.edge_index
    assert torch.allclose(transform.edge_weight, expected[row, col])


def test_feature_correlation_graph_forward():
    x = toy_features()
    x_train, x_test = x[:40], x[40:]

    transform = FeatureCorrelationGraph(threshold=0.9).fit(x_train)
    edge_index = transform.edge_index.clone()
    edge_weight = transform.edge_weight.clone()

    data_list = [transform(Data(x=sample.view(-1, 1))) for sample in x_test]
    for data in data_list:
        assert torch.equal(data.edge_index, edge_index)
        assert torch.equal(data.edge_weight, edge_weight)
        assert data.num_nodes == 5

    # Transforming other samples does not change the fitted graph:
    transform(Data(x=100 * torch.randn(5, 1)))
    assert torch.equal(transform.edge_index, edge_index)
    assert torch.equal(transform.edge_weight, edge_weight)

    with pytest.raises(ValueError, match="fitted on 5 features"):
        transform(Data(x=torch.randn(4, 1)))


def test_feature_correlation_graph_errors():
    with pytest.raises(ValueError, match="'pearson' or 'spearman'"):
        FeatureCorrelationGraph('kendall', threshold=0.5)
    with pytest.raises(ValueError, match="At least one of"):
        FeatureCorrelationGraph()
    with pytest.raises(ValueError, match="positive integer"):
        FeatureCorrelationGraph(k=0)

    transform = FeatureCorrelationGraph(threshold=0.5)
    with pytest.raises(RuntimeError, match="not fitted"):
        transform(Data(x=torch.randn(3, 1)))

    with pytest.raises(ValueError, match="two-dimensional"):
        transform.fit(torch.randn(10))
    with pytest.raises(ValueError, match="floating-point"):
        transform.fit(torch.ones(10, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="At least two samples"):
        transform.fit(torch.randn(1, 3))

    x = torch.randn(10, 3)
    x[2, 1] = float('nan')
    with pytest.raises(ValueError, match="NaN"):
        transform.fit(x)
