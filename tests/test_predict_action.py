import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from libuplift.base import UpliftRegressorMixin, UpliftClassifierMixin
from libuplift.meta import TLearnerUpliftRegressor, TLearnerUpliftClassifier

# predicted uplifts for 3 samples and 2 treatments
U = np.array([[ 0.5,  0.2],
              [-0.1, -0.3],
              [ 0.1,  0.4]])


class _FixedRegressor(UpliftRegressorMixin):
    """Uplift regressor returning fixed predictions."""
    def __init__(self, pred, n_trt):
        self.pred, self.n_trt_ = pred, n_trt
    def predict(self, X):
        return self.pred


class _FixedClassifier(UpliftClassifierMixin):
    """Uplift classifier returning fixed predictions."""
    def __init__(self, pred, n_trt, n_classes):
        self.pred, self.n_trt_, self.n_classes_ = pred, n_trt, n_classes
    def predict(self, X):
        return self.pred


def test_regressor_single_treatment():
    m = _FixedRegressor(np.array([0.3, -0.2, 0.0]), n_trt=1)
    np.testing.assert_array_equal(m.predict_action(None), [1, 0, 0])


def test_regressor_multi_treatment():
    m = _FixedRegressor(U, n_trt=2)
    # control is chosen when no treatment has positive uplift
    np.testing.assert_array_equal(m.predict_action(None), [1, 0, 2])


def test_classifier_single_treatment():
    u = np.array([0.3, -0.2, 0.0])
    m = _FixedClassifier(np.column_stack([-u, u]), n_trt=1, n_classes=2)
    np.testing.assert_array_equal(m.predict_action(None), [1, 0, 0])
    np.testing.assert_array_equal(m.predict_action(None, pos_label=0),
                                  [0, 1, 0])


def test_classifier_multi_treatment():
    # shape (n_samples, n_trt, n_classes); class 0 uplift is -class 1 uplift
    m = _FixedClassifier(np.stack([-U, U], axis=2), n_trt=2, n_classes=2)
    a = m.predict_action(None)
    assert a.shape == (3,)
    np.testing.assert_array_equal(a, [1, 0, 2])
    np.testing.assert_array_equal(m.predict_action(None, pos_label=0),
                                  [0, 2, 0])


def test_classifier_multiclass_requires_pos_label():
    pred = np.zeros((3, 2, 3))
    pred[:, :, 2] = U
    m = _FixedClassifier(pred, n_trt=2, n_classes=3)
    with pytest.raises(RuntimeError):
        m.predict_action(None)
    np.testing.assert_array_equal(m.predict_action(None, pos_label=2),
                                  [1, 0, 2])


@pytest.mark.parametrize("pos_label", [-1, 2])
def test_classifier_invalid_pos_label(pos_label):
    m = _FixedClassifier(np.stack([-U, U], axis=2), n_trt=2, n_classes=2)
    with pytest.raises(ValueError):
        m.predict_action(None, pos_label=pos_label)


@pytest.mark.parametrize("n_trt", [1, 2])
def test_fitted_models_return_one_action_per_sample(n_trt):
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, 3))
    trt = rng.integers(0, n_trt + 1, n)
    y_cls = rng.integers(0, 2, n)
    y_reg = rng.normal(size=n)

    for model, y in [(TLearnerUpliftClassifier(LogisticRegression()), y_cls),
                     (TLearnerUpliftRegressor(LinearRegression()), y_reg)]:
        model.fit(X, y, trt, n_trt=n_trt)
        a = model.predict_action(X)
        assert a.shape == (n,)
        assert set(np.unique(a)) <= set(range(n_trt + 1))
