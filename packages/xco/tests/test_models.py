"""XCO scoring, explanation and policy-training contracts."""

import numpy as np
import pytest

from xco import Linear, ModelTree


def test_linear_and_tree_match_sklearn_decisions() -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    def baseline():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5)) * [1, 10, 0.1, 3, 1] + [0, 5, -2, 0, 1]
    y = (X @ [1, 0.2, -3, 0.5, 0] + 5 * rng.normal(size=len(X)) > 0).astype(int)
    names = list("abcde")
    tree = ModelTree(names, depth=2, min_leaf=50).fit(X, y)
    reference = DecisionTreeClassifier(max_depth=2, min_samples_leaf=50, random_state=0).fit(X, y)
    ids = reference.apply(X)
    expected = np.empty(len(X))
    assert len(tree.leaves) == len(np.unique(ids)) > 1
    for node in np.unique(ids):
        rows = ids == node
        expected[rows] = baseline().fit(X[rows], y[rows]).decision_function(X[rows])
    np.testing.assert_allclose(tree.score(X), expected, atol=1e-14)
    np.testing.assert_allclose(tree.contributions(X).sum(1), expected, atol=1e-14)
    model = Linear(names).fit(X, y)
    np.testing.assert_allclose(model.score(X), baseline().fit(X, y).predict_proba(X)[:, 1])
    assert "logit" in model.describe() and "if" in tree.describe()


def test_model_tree_bias_accounts_for_pure_leaves() -> None:
    pytest.importorskip("sklearn")
    X = np.array([[0, 1], [1, 1], [0, 0], [1, 0]])
    tree = ModelTree(["x", "state"], split_on=["state"], min_leaf=1).fit(X, X[:, 1])
    assert len(tree.leaves) == 2
    values = tree.contributions(X)
    np.testing.assert_array_equal(values[:, :-1], 0)
    np.testing.assert_array_equal(values[:, -1], tree.score(X))
    assert np.isfinite(values).all() and values[0, -1] > 0 > values[-1, -1]


def test_linear_policy_keeps_raw_logits_even_at_saturation():
    policy = Linear.from_weights(["distance"], [50.0], 0.0, [0.0], [1.0])
    np.testing.assert_array_equal(policy.score(np.array([[1.0], [2.0]])), [50.0, 100.0])
