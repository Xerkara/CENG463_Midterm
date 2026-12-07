"""Model factory: one place that turns (family, params) into a full,
leakage-safe sklearn Pipeline. Used by Q2, Q4 and Q5 so that frozen
configurations are rebuilt identically."""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import N_JOBS, SEED, prep_categorical_nb, prep_linear, prep_tree


def build(family: str, params: dict | None = None) -> Pipeline:
    p = dict(params or {})
    if family == "Dummy":
        return Pipeline([("prep", prep_linear()), ("clf", DummyClassifier(strategy="most_frequent"))])
    if family == "LogReg":
        return Pipeline([("prep", prep_linear()),
                         ("clf", LogisticRegression(max_iter=5000, **p))])
    if family == "NaiveBayes":
        rep = p.pop("representation")
        if rep == "gaussian":
            return Pipeline([("prep", prep_linear()), ("clf", GaussianNB(**p))])
        n_bins = p.pop("n_bins")
        return Pipeline([("prep", prep_categorical_nb(n_bins)), ("clf", CategoricalNB(**p))])
    if family == "kNN":
        return Pipeline([("prep", prep_linear()),
                         ("clf", KNeighborsClassifier(n_jobs=N_JOBS, **p))])
    if family == "DecisionTree":
        return Pipeline([("prep", prep_tree()),
                         ("clf", DecisionTreeClassifier(random_state=SEED, **p))])
    if family == "RandomForest":
        return Pipeline([("prep", prep_tree()),
                         ("clf", RandomForestClassifier(random_state=SEED, n_jobs=N_JOBS, **p))])
    if family == "AdaBoost":
        return Pipeline([("prep", prep_tree()),
                         ("clf", AdaBoostClassifier(random_state=SEED, **p))])
    if family == "GradBoost":
        return Pipeline([("prep", prep_tree()),
                         ("clf", GradientBoostingClassifier(random_state=SEED, **p))])
    raise ValueError(family)
