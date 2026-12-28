"""
CSE 445: Machine Learning - Assignment #3 (Problem #2)
ml_tools.py: Baseline & Advanced Scikit-Learn + PyTorch ML Tool Registry
Author: ASM Tayeeb (ID: 2231942042)
Reference: Machine Learning with PyTorch and Scikit-Learn (Raschka, Liu, Mirjalili)
"""

import json
import math
import warnings
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import accuracy_score, f1_score

import torch
import torch.nn as nn
import torch.optim as optim

warnings.filterwarnings("ignore", category=UserWarning)

DATASETS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}


def _set_seeds(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------
# BASELINE TOOL 1: Dataset Summary (EDA)
# ----------------------------------------------------------------------
def load_dataset_summary(dataset_name: str) -> str:
    """Loads a standard benchmark dataset and returns summary statistics as JSON."""
    if not isinstance(dataset_name, str):
        return json.dumps({
            "error": f"Invalid type for dataset_name: expected str, got {type(dataset_name).__name__}.",
            "valid_datasets": list(DATASETS.keys()),
        })
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({
            "error": f"Unknown dataset '{name}'.",
            "valid_datasets": list(DATASETS.keys()),
            "recovery_hint": f"Retry with dataset_name set to one of {list(DATASETS.keys())}.",
        })

    data = DATASETS[name]()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    class_counts = {str(k): int(v) for k, v in zip(*np.unique(data.target, return_counts=True))}

    return json.dumps({
        "dataset": name,
        "n_samples": int(df.shape[0]),
        "n_features": int(len(data.feature_names)),
        "feature_names": list(data.feature_names),
        "classes": [str(c) for c in np.unique(data.target)],
        "class_distribution": class_counts,
        "missing_values": int(df.isnull().sum().sum()),
    })


# ----------------------------------------------------------------------
# BASELINE TOOL 2: Scikit-Learn Classification & Cross-Validation
# ----------------------------------------------------------------------
def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    """Trains a Scikit-Learn classifier (decision_tree, logistic_regression, random_forest)."""
    name = str(dataset_name).lower().strip()
    if name not in DATASETS:
        return json.dumps({
            "error": f"Dataset '{name}' not found.",
            "valid_datasets": list(DATASETS.keys()),
            "recovery_hint": f"Use one of {list(DATASETS.keys())}.",
        })

    try:
        test_size = float(test_size)
    except (TypeError, ValueError):
        return json.dumps({
            "error": f"Invalid test_size '{test_size}'. Must be a float strictly between 0.05 and 0.5.",
            "recovery_hint": "Retry with test_size=0.2.",
        })

    if not (0.05 <= test_size <= 0.5):
        return json.dumps({
            "error": f"test_size={test_size} is out of valid range [0.05, 0.5].",
            "recovery_hint": "Retry with test_size=0.2.",
        })

    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=test_size, random_state=42, stratify=data.target
    )

    mtype = str(model_type).lower().strip()
    if mtype == "decision_tree":
        clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    elif mtype == "logistic_regression":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])
    elif mtype == "random_forest":
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
    else:
        return json.dumps({
            "error": f"Unsupported model '{mtype}'.",
            "valid_models": ["decision_tree", "logistic_regression", "random_forest"],
            "recovery_hint": "Retry with model_type in ['decision_tree', 'logistic_regression', 'random_forest'], or use tune_hyperparameters for 'svc'.",
        })

    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, data.data, data.target, cv=cv)

    return json.dumps({
        "model": mtype,
        "dataset": name,
        "test_size": test_size,
        "test_accuracy": round(float(acc), 4),
        "test_macro_f1": round(float(f1), 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
    })


# ----------------------------------------------------------------------
# BASELINE TOOL 3: PyTorch Baseline Multilayer Perceptron (MLP)
# ----------------------------------------------------------------------
def train_pytorch_mlp(
    dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01
) -> str:
    """Trains a baseline PyTorch Multilayer Perceptron on the selected classification dataset."""
    _set_seeds(42)
    name = str(dataset_name).lower().strip()
    if name not in DATASETS:
        return json.dumps({
            "error": f"Dataset '{name}' not found.",
            "valid_datasets": list(DATASETS.keys()),
        })

    hidden_dim = int(hidden_dim)
    epochs = int(epochs)
    lr = float(lr)

    if hidden_dim <= 0 or epochs <= 0 or lr <= 0:
        return json.dumps({
            "error": f"Invalid hyperparameters: hidden_dim={hidden_dim}, epochs={epochs}, lr={lr}. All must be > 0.",
            "recovery_hint": "Use positive values such as hidden_dim=32, epochs=50, lr=0.01.",
        })

    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )

    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-7
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_test, dtype=torch.float32)
    y_val_t = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, len(np.unique(data.target))),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    final_loss = None
    for ep in range(epochs):
        optimizer.zero_grad()
        logits = model(X_t)
        loss = criterion(logits, y_t)
        if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 1e6:
            return json.dumps({
                "error": f"Numerical instability (NaN/Inf/exploding loss={loss.item()}) at epoch {ep + 1} with lr={lr}.",
                "recovery_hint": "Reduce learning rate lr to a stable value such as 0.01 or 0.001 and retry.",
            })
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    with torch.no_grad():
        test_preds = torch.argmax(model(X_val_t), dim=1)
        acc = (test_preds == y_val_t).float().mean().item()

    return json.dumps({
        "framework": "PyTorch",
        "model": "baseline_mlp",
        "dataset": name,
        "hidden_dim": hidden_dim,
        "epochs": epochs,
        "lr": lr,
        "final_loss": round(final_loss, 4),
        "test_accuracy": round(float(acc), 4),
    })


# ----------------------------------------------------------------------
# ADVANCED TOOL 1 (Task 2.2.1): Hyperparameter Tuning (SVC / Decision Tree)
# ----------------------------------------------------------------------
def tune_hyperparameters(
    dataset_name: str,
    model_type: str = "svc",
    search_type: str = "grid",
    cv: int = 5,
) -> str:
    """
    Runs GridSearchCV or RandomizedSearchCV for Support Vector Classifiers (svc)
    or Decision Trees (decision_tree) using stratified k-fold cross-validation.
    """
    name = str(dataset_name).lower().strip()
    if name not in DATASETS:
        return json.dumps({
            "error": f"Dataset '{name}' not found.",
            "valid_datasets": list(DATASETS.keys()),
        })

    mtype = str(model_type).lower().strip()
    stype = str(search_type).lower().strip()
    cv = int(cv)
    if cv < 2 or cv > 10:
        return json.dumps({
            "error": f"Invalid cv={cv}. Must be an integer between 2 and 10.",
            "recovery_hint": "Retry with cv=5.",
        })
    if stype not in ("grid", "random"):
        return json.dumps({
            "error": f"Unsupported search_type '{stype}'. Use 'grid' or 'random'.",
            "recovery_hint": "Retry with search_type='grid' or search_type='random'.",
        })

    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    if mtype == "svc":
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(random_state=42)),
        ])
        param_grid = {
            "clf__C": [0.1, 1.0, 10.0, 100.0],
            "clf__kernel": ["linear", "rbf"],
            "clf__gamma": ["scale", 0.01, 0.1],
        }
    elif mtype == "decision_tree":
        pipe = Pipeline([
            ("clf", DecisionTreeClassifier(random_state=42)),
        ])
        param_grid = {
            "clf__criterion": ["gini", "entropy"],
            "clf__max_depth": [2, 3, 4, 6, 8, None],
            "clf__min_samples_split": [2, 5, 10],
        }
    else:
        return json.dumps({
            "error": f"Unsupported model_type '{mtype}' for hyperparameter tuning.",
            "valid_models": ["svc", "decision_tree"],
            "recovery_hint": "Retry with model_type='svc' or model_type='decision_tree'.",
        })

    if stype == "grid":
        search = GridSearchCV(pipe, param_grid, cv=skf, scoring="accuracy", n_jobs=-1)
    else:
        search = RandomizedSearchCV(
            pipe, param_grid, n_iter=10, cv=skf, scoring="accuracy", random_state=42, n_jobs=-1
        )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    test_preds = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    full_cv_scores = cross_val_score(best_model, data.data, data.target, cv=skf)

    clean_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return json.dumps({
        "tool": "tune_hyperparameters",
        "dataset": name,
        "model": mtype,
        "search_type": stype,
        "cv_folds": cv,
        "best_params": clean_params,
        "best_train_cv_accuracy": round(float(search.best_score_), 4),
        "full_cv_mean_accuracy": round(float(full_cv_scores.mean()), 4),
        "full_cv_std": round(float(full_cv_scores.std()), 4),
        "test_accuracy": round(float(test_acc), 4),
    })


# ----------------------------------------------------------------------
# ADVANCED TOOL 2 (Task 2.2.2): PCA & Sequential Feature Selection
# ----------------------------------------------------------------------
def feature_selection_and_pca(
    dataset_name: str,
    method: str = "pca",
    n_components: int = 2,
    direction: str = "forward",
) -> str:
    """
    Performs dimensionality reduction via PCA or Sequential Feature Selection (sfs),
    followed by 5-fold cross-validated Logistic Regression evaluation.
    """
    name = str(dataset_name).lower().strip()
    if name not in DATASETS:
        return json.dumps({
            "error": f"Dataset '{name}' not found.",
            "valid_datasets": list(DATASETS.keys()),
        })

    data = DATASETS[name]()
    n_features = data.data.shape[1]
    n_components = int(n_components)
    method = str(method).lower().strip()

    if n_components < 1 or n_components >= n_features:
        return json.dumps({
            "error": (
                f"Shape mismatch: n_components={n_components} is invalid for dataset '{name}' "
                f"which has {n_features} features (must satisfy 1 <= n_components < {n_features})."
            ),
            "recovery_hint": f"Retry with n_components between 1 and {n_features - 1} (e.g., {min(5, n_features - 1)}).",
        })

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_clf = LogisticRegression(max_iter=1000, random_state=42)

    if method == "pca":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data.data)
        pca_probe = PCA(n_components=n_components, random_state=42).fit(X_scaled)
        var_ratios = [round(float(v), 4) for v in pca_probe.explained_variance_ratio_]

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=42)),
            ("clf", base_clf),
        ])
        cv_scores = cross_val_score(pipe, data.data, data.target, cv=skf)
        return json.dumps({
            "tool": "feature_selection_and_pca",
            "method": "pca",
            "dataset": name,
            "original_features": int(n_features),
            "n_components": n_components,
            "explained_variance_ratio": var_ratios,
            "cumulative_variance_retained": round(float(sum(pca_probe.explained_variance_ratio_)), 4),
            "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
            "cv_std": round(float(cv_scores.std()), 4),
        })

    elif method == "sfs":
        direction = str(direction).lower().strip()
        if direction not in ("forward", "backward"):
            return json.dumps({
                "error": f"Invalid direction '{direction}' for SFS. Must be 'forward' or 'backward'.",
                "recovery_hint": "Retry with direction='forward'.",
            })

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data.data)
        sfs = SequentialFeatureSelector(
            base_clf,
            n_features_to_select=n_components,
            direction=direction,
            cv=3,
            n_jobs=-1,
        )
        sfs.fit(X_scaled, data.target)
        mask = sfs.get_support()
        selected_names = [str(f) for f, keep in zip(data.feature_names, mask) if keep]

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", base_clf),
        ])
        cv_scores = cross_val_score(pipe, data.data[:, mask], data.target, cv=skf)
        return json.dumps({
            "tool": "feature_selection_and_pca",
            "method": "sfs",
            "direction": direction,
            "dataset": name,
            "original_features": int(n_features),
            "n_selected": n_components,
            "selected_features": selected_names,
            "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
            "cv_std": round(float(cv_scores.std()), 4),
        })

    else:
        return json.dumps({
            "error": f"Unsupported method '{method}'. Expected 'pca' or 'sfs'.",
            "recovery_hint": "Retry with method='pca' or method='sfs'.",
        })


# ----------------------------------------------------------------------
# ADVANCED TOOL 3 (Task 2.2.3): Regularized Deep PyTorch MLP
# ----------------------------------------------------------------------
class RegularizedMLP(nn.Module):
    """Configurable deep PyTorch MLP with BatchNorm1d, ReLU, and Dropout."""

    def __init__(self, input_dim: int, hidden_dims: list, num_classes: int,
                 dropout_rate: float = 0.2, use_batchnorm: bool = True):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(p=dropout_rate))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_regularized_pytorch_mlp(
    dataset_name: str,
    hidden_dims: list = None,
    dropout_rate: float = 0.2,
    use_batchnorm: bool = True,
    epochs: int = 80,
    lr: float = 0.01,
    scheduler_type: str = "step",
) -> str:
    """
    Trains a deep PyTorch classifier with Dropout, BatchNorm1d, and LR scheduling
    (StepLR or ReduceLROnPlateau), with explicit NaN/exploding-loss guardrails.
    """
    _set_seeds(42)
    name = str(dataset_name).lower().strip()
    if name not in DATASETS:
        return json.dumps({
            "error": f"Dataset '{name}' not found.",
            "valid_datasets": list(DATASETS.keys()),
        })

    if hidden_dims is None:
        hidden_dims = [64, 32]
    if isinstance(hidden_dims, int):
        hidden_dims = [hidden_dims]
    if not isinstance(hidden_dims, list) or len(hidden_dims) == 0 or any(int(h) <= 0 for h in hidden_dims):
        return json.dumps({
            "error": f"Invalid hidden_dims={hidden_dims}. Provide a non-empty list of positive integers.",
            "recovery_hint": "Retry with hidden_dims=[64, 32].",
        })
    hidden_dims = [int(h) for h in hidden_dims]

    dropout_rate = float(dropout_rate)
    epochs = int(epochs)
    lr = float(lr)
    use_batchnorm = bool(use_batchnorm)
    scheduler_type = str(scheduler_type).lower().strip()

    if not (0.0 <= dropout_rate < 1.0):
        return json.dumps({
            "error": f"Invalid dropout_rate={dropout_rate}. Must satisfy 0.0 <= dropout_rate < 1.0.",
            "recovery_hint": "Retry with dropout_rate=0.2.",
        })
    if lr <= 0.0 or lr > 10.0:
        return json.dumps({
            "error": f"Unsafe learning rate lr={lr} (causes gradient explosion / NaN loss).",
            "recovery_hint": "Retry with a stable learning rate such as lr=0.01 or lr=0.005.",
        })
    if scheduler_type not in ("step", "plateau"):
        return json.dumps({
            "error": f"Unsupported scheduler_type '{scheduler_type}'. Use 'step' or 'plateau'.",
            "recovery_hint": "Retry with scheduler_type='step' or scheduler_type='plateau'.",
        })

    data = DATASETS[name]()
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    X_va_t = torch.tensor(X_val, dtype=torch.float32)
    y_va_t = torch.tensor(y_val, dtype=torch.long)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)
    y_te_t = torch.tensor(y_test, dtype=torch.long)

    num_classes = len(np.unique(data.target))
    model = RegularizedMLP(
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        use_batchnorm=use_batchnorm,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    if scheduler_type == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.5)
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    final_train_loss = None
    final_val_loss = None
    for ep in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr_t)
        loss = criterion(logits, y_tr_t)
        if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 1e5:
            return json.dumps({
                "error": f"NaN or exploding loss ({loss.item()}) detected at epoch {ep + 1} with lr={lr}.",
                "recovery_hint": "Retry with a smaller lr (e.g., lr=0.005) and use_batchnorm=True.",
            })
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_va_t), y_va_t)

        if scheduler_type == "step":
            scheduler.step()
        else:
            scheduler.step(val_loss.item())

        final_train_loss = float(loss.item())
        final_val_loss = float(val_loss.item())

    model.eval()
    with torch.no_grad():
        val_acc = (torch.argmax(model(X_va_t), dim=1) == y_va_t).float().mean().item()
        test_preds = torch.argmax(model(X_te_t), dim=1)
        test_acc = (test_preds == y_te_t).float().mean().item()
        test_f1 = f1_score(y_test, test_preds.numpy(), average="macro")

    final_lr = optimizer.param_groups[0]["lr"]
    return json.dumps({
        "framework": "PyTorch",
        "model": "regularized_deep_mlp",
        "dataset": name,
        "hidden_dims": hidden_dims,
        "dropout_rate": dropout_rate,
        "use_batchnorm": use_batchnorm,
        "scheduler_type": scheduler_type,
        "initial_lr": lr,
        "final_lr": round(float(final_lr), 6),
        "epochs": epochs,
        "final_train_loss": round(final_train_loss, 4),
        "final_val_loss": round(final_val_loss, 4),
        "val_accuracy": round(float(val_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
    })


AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_hyperparameters": tune_hyperparameters,
    "feature_selection_and_pca": feature_selection_and_pca,
    "train_regularized_pytorch_mlp": train_regularized_pytorch_mlp,
}
