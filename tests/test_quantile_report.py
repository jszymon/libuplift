import numpy as np
import pytest

from libuplift.metrics import quantile_report


@pytest.fixture
def data():
    y_true = np.array([1, 1, 1, 0, 0, 0, 1, 1])
    y_score = np.array([0.9, 0.8, 0.3, 0.1, 0.7, 0.6, 0.2, 0.4])
    trt = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    return y_true, y_score, trt


def test_quantile_report_dict(data):
    y_true, y_score, trt = data
    r = quantile_report(y_true, y_score, trt, n_trt=1, n_quantiles=2,
                        show_outcomes=True, show_counts=True,
                        output_dict=True)
    assert list(r.keys()) == ["0-50%", "50-100%", "overall"]
    assert r["0-50%"] == {"uplift": 1.0, "control": 0.0, "treatment": 1.0,
                          "n_control": 2, "n_treatment": 2}
    assert r["50-100%"]["uplift"] == pytest.approx(-0.5)
    assert r["overall"]["uplift"] == pytest.approx(0.25)
    assert r["overall"]["n_control"] == 4


def test_quantile_report_deciles_default(data):
    y_true, y_score, trt = data
    r = quantile_report(y_true, y_score, trt, n_trt=1, output_dict=True)
    assert len(r) == 11
    assert next(iter(r)) == "0-10%"
    assert list(r)[-2] == "90-100%"


def test_quantile_report_weights(data):
    y_true, y_score, trt = data
    r1 = quantile_report(y_true, y_score, trt, n_trt=1, n_quantiles=2,
                         output_dict=True)
    r2 = quantile_report(y_true, y_score, trt, n_trt=1, n_quantiles=2,
                         sample_weight=np.full(len(trt), 2.0),
                         show_counts=True, output_dict=True)
    for k in r1:
        assert r1[k]["uplift"] == pytest.approx(r2[k]["uplift"])
    assert r2["overall"]["n_control"] == pytest.approx(8.0)


def test_quantile_report_multiple_models(data):
    y_true, y_score, trt = data
    r = quantile_report(y_true, [y_score, -y_score], trt, n_trt=1,
                        n_quantiles=2, model_names=["a", "b"],
                        output_dict=True)
    assert list(r) == ["a", "b"]
    assert r["a"]["0-50%"]["uplift"] == r["b"]["50-100%"]["uplift"]

    r = quantile_report(y_true, {"x": y_score, "y": -y_score}, trt, n_trt=1,
                        n_quantiles=2, output_dict=True)
    assert list(r) == ["x", "y"]

    txt = quantile_report(y_true, {"x": y_score, "y": -y_score}, trt,
                          n_trt=1, n_quantiles=2)
    lines = txt.splitlines()
    assert lines[0].split() == ["x", "y"]
    assert lines[1].split() == ["uplift", "uplift"]
    assert lines[3].split() == ["0-50%", "1.000", "-0.500"]

    with pytest.raises(ValueError):
        quantile_report(y_true, {"x": y_score}, trt, n_trt=1,
                        model_names=["z"])
    with pytest.raises(ValueError):
        quantile_report(y_true, [y_score, y_score], trt, n_trt=1,
                        model_names=["z"])


def test_quantile_report_multiple_treatments():
    rng = np.random.default_rng(0)
    n = 300
    trt = rng.integers(0, 3, n)
    y_true = rng.integers(0, 2, n)
    y_score = rng.random(n)
    r = quantile_report(y_true, y_score, trt, n_trt=2, n_quantiles=3,
                        show_outcomes=True, output_dict=True)
    row = r["overall"]
    assert set(row) == {"uplift_1", "uplift_2", "control",
                        "treatment_1", "treatment_2"}
    assert row["uplift_2"] == pytest.approx(row["treatment_2"]
                                            - row["control"])



def test_quantile_report_2d_scores(data):
    y_true, y_score, trt = data
    S = np.column_stack([y_score, -y_score])
    r_list = quantile_report(y_true, [y_score, -y_score], trt, n_trt=1,
                             n_quantiles=2, output_dict=True)
    r_2d = quantile_report(y_true, S, trt, n_trt=1, n_quantiles=2,
                           output_dict=True)
    assert r_2d == r_list
    assert list(r_2d) == ["model 1", "model 2"]
    r = quantile_report(y_true, S, trt, n_trt=1, n_quantiles=2,
                        model_names=["a", "b"], output_dict=True)
    assert list(r) == ["a", "b"]


def test_quantile_report_dataframe_scores(data):
    pd = pytest.importorskip("pandas")
    y_true, y_score, trt = data
    df = pd.DataFrame({"x": y_score, "y": -y_score})
    r = quantile_report(y_true, df, trt, n_trt=1, n_quantiles=2,
                        output_dict=True)
    assert list(r) == ["x", "y"]
    assert r["x"]["0-50%"]["uplift"] == pytest.approx(1.0)
    r = quantile_report(y_true, df, trt, n_trt=1, n_quantiles=2,
                        model_names=["a", "b"], output_dict=True)
    assert list(r) == ["a", "b"]


def test_plot_quantile_report(data):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from libuplift.metrics import plot_quantile_report

    y_true, y_score, trt = data
    r = quantile_report(y_true, y_score, trt, n_trt=1, n_quantiles=2,
                        show_counts=True, output_dict=True)
    fig, ax = plt.subplots()
    assert plot_quantile_report(r, ax=ax) is ax
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx([1.0, -0.5])
    assert ax.get_ylabel() == "uplift"
    plt.close(fig)

    r = quantile_report(y_true, {"a": y_score, "b": -y_score}, trt,
                        n_trt=1, n_quantiles=2, show_counts=True,
                        output_dict=True)
    fig, ax = plt.subplots()
    plot_quantile_report(r, column="n_control", ax=ax)
    assert len(ax.patches) == 4
    legend = {t.get_text() for t in ax.get_legend().get_texts()}
    assert legend == {"a", "b", "overall"}
    with pytest.raises(ValueError):
        plot_quantile_report(r, column="no such column", ax=ax)
    with pytest.raises(ValueError, match="show_outcomes"):
        plot_quantile_report(r, column="outcomes", ax=ax)
    plt.close(fig)

    # control and treatment bars side by side
    fig, ax = plt.subplots()
    plot_quantile_report(r, column="counts", ax=ax)
    assert len(ax.patches) == 8  # 2 quantiles x 2 models x 2 groups
    xs = sorted((p.get_x(), p.get_height()) for p in ax.patches)
    # first quantile, model a: control then treatment, adjacent
    assert [h for _, h in xs[:2]] == [2, 2]
    legend = {t.get_text() for t in ax.get_legend().get_texts()}
    assert {"a control", "a treatment", "b control", "b treatment",
            "overall control", "overall treatment"} == legend
    assert ax.get_ylabel() == "number of records"
    plt.close(fig)
