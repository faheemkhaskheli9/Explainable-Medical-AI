"""Transparent and black-box baselines plus known-function controls."""
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import generator_probability


def fit_models(train, seed):
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(random_state=seed)),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=seed),
        "boosted": HistGradientBoostingClassifier(max_iter=30, max_leaf_nodes=8,
                                                  random_state=seed),
    }
    return {name: model.fit(train.x, train.y) for name, model in models.items()}


def predict(model, x):
    return model.predict_proba(x)[:, 1]


def informative_oracle(x):
    return generator_probability(x)


def shortcut_oracle(x):
    return expit(3 * x[:, 4])
