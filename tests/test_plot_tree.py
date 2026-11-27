import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from libuplift.tree import UpliftTreeClassifier, plot_tree


@pytest.fixture
def fitted_tree():
    rng = np.random.RandomState(0)
    n = 2000
    X = rng.randn(n, 3)
    trt = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.2 + 0.3 * trt * (X[:, 0] > 0))
    return UpliftTreeClassifier(max_depth=3).fit(X, y, trt, n_trt=1)


def _count_nodes(node):
    if node.is_leaf():
        return 1
    return 1 + _count_nodes(node.left) + _count_nodes(node.right)


def test_plot_tree(fitted_tree):
    fig, ax = plt.subplots()
    anns = plot_tree(fitted_tree, ax=ax, filled=True, node_ids=True,
                     feature_names=["a", "b", "c"])
    assert len(anns) == _count_nodes(fitted_tree.tree_)
    assert anns[0].get_text().startswith("node #0\na <= ")
    assert "uplift = " in anns[0].get_text()
    plt.close(fig)


def test_plot_tree_max_depth(fitted_tree):
    fig, ax = plt.subplots()
    anns = plot_tree(fitted_tree, ax=ax, max_depth=0, label="none",
                     proportion=True, fontsize=8)
    assert len(anns) == 2
    assert anns[1].get_text() == "(...)"
    assert anns[0].get_fontsize() == 8
    plt.close(fig)


def test_plot_tree_not_fitted():
    with pytest.raises(ValueError):
        plot_tree(UpliftTreeClassifier())


def test_plot_tree_zoom_rescales_font(fitted_tree):
    fig, ax = plt.subplots()
    anns = plot_tree(fitted_tree, ax=ax, fontsize=8)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ax.set_xlim(x0, (x0 + x1) / 2)
    ax.set_ylim(y0, (y0 + y1) / 2)
    assert anns[0].get_fontsize() == pytest.approx(16)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    assert anns[0].get_fontsize() == pytest.approx(8)
    # replotting on the same axes does not accumulate callbacks
    plot_tree(fitted_tree, ax=ax)
    assert len(ax.callbacks.callbacks["xlim_changed"]) == 1
    plt.close(fig)
