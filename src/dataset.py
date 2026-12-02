"""
bunch of helpersused by train.py, evaluate.py and ablation.py:

- load the saved features
- build the feature matrix X from a chosen list of feature groups
- make the (fixed) train/test split
- build the sklearn pipeline: scaling -> group weighting -> optional PCA -> classifier
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import FEATURES_FILE, HISTOGRAM_GROUPS, RANDOM_SEED, SPLIT_FILE


def load_features():
    data = np.load(FEATURES_FILE)
    return {key: data[key] for key in data.files}


def build_matrix(data, groups):
    """
    concatenate chosen feature groups into one matrix X.
    returns X and the list of group sizes (needed for GroupWeighter).
    """
    blocks, sizes = [], []
    for group in groups:
        block = data[group].astype(np.float64)
        if group in HISTOGRAM_GROUPS:
            block = np.sqrt(block)
        blocks.append(block)
        sizes.append(block.shape[1])
    return np.hstack(blocks), sizes


def split_indices(data):
    # train test split (currently 80/20)
    #  test images are markes 'test in SPLIT_FILE and all else is train
    # returned indices are always same


    index = pd.read_csv(SPLIT_FILE)
    test_images = set(index.loc[index["split13"] == "test", "rel_path"])
    image_names = [f"{Path(p).parent.name}/{Path(p).name}" for p in data["paths"]]   # "Class/file.jpg"
    is_test = np.array([name in test_images for name in image_names])
    indices = np.arange(len(image_names))
    return indices[~is_test], indices[is_test]


class GroupWeighter(BaseEstimator, TransformerMixin):
    """
    Multiply each feature group by 1/sqrt(group size).

    After standardisation every column has variance 1, so a 128-dim group would
    otherwise count 128 times more than a 1-dim one in distances and PCA.
    With this weighting each group contributes the same total variance.
    """

    def __init__(self, group_sizes):
        self.group_sizes = group_sizes

    def fit(self, X, y=None):
        self.weights_ = np.concatenate([np.full(n, 1 / np.sqrt(n)) for n in self.group_sizes])
        return self

    def transform(self, X):
        return X * self.weights_


CLASSIFIERS = {
    "knn": KNeighborsClassifier(),
    "svm": SVC(kernel="rbf", cache_size=1000),  # DEFAULT CACHE SIZE: 1000
    "rf": RandomForestClassifier(n_estimators=500, random_state=RANDOM_SEED, n_jobs=-1),
}

# hyperparams tried by GridSearchCV in train.py.
# note: 'pca' = 'passthrough' means "no PCA"; PCA(0.95) keeps 95 % of the variance.
PARAM_GRIDS = {
    "knn": {
        "pca": ["passthrough", PCA(n_components=0.95, random_state=RANDOM_SEED)],
        "clf__n_neighbors": [1, 3, 5, 9, 15, 25],
        "clf__weights": ["uniform", "distance"],
    },
    "svm": {   # small grid: an RBF SVM on ~34k images takes like minutes per fit
        "pca": ["passthrough"],
        "clf__C": [3, 10, 30],
        "clf__gamma": ["scale"],
    },
    "rf": {   # trees don't need scaling or PCA
        "clf__max_features": ["sqrt", 0.2],
        "clf__min_samples_leaf": [1, 3],
    },
}


def make_pipeline(model_name, group_sizes):
    return Pipeline([
        ("scale", StandardScaler()),
        ("weight", GroupWeighter(group_sizes)),
        ("pca", "passthrough"),
        ("clf", clone(CLASSIFIERS[model_name])),
    ])
