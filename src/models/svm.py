"""
SVM Classifier for hand gesture recognition.

Trains an SVM on either raw normalized landmarks or CNN-extracted features.
Supports grid search for hyperparameter tuning.
"""

import os
import pickle

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class HandGestureSVM:
    """SVM classifier wrapper for hand gesture landmark data."""

    def __init__(self, kernel="rbf", C=1.0, gamma="scale"):
        self.model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, X_train, y_train):
        """
        Fit the SVM classifier.

        Args:
            X_train: numpy array (N, D) - features
            y_train: numpy array (N,) - labels
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_fitted = True

    def predict(self, X):
        """Predict classes for input features."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X):
        """Predict class probabilities for input features."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def evaluate(self, X_test, y_test, class_names=None):
        """
        Evaluate on test set.

        Returns:
            dict with accuracy, classification_report, confusion_matrix
        """
        y_pred = self.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        return {
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm,
            "y_pred": y_pred,
        }

    def save(self, filepath):
        """Save model and scaler to file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler}, f)
        print(f"SVM saved to {filepath}")

    def load(self, filepath):
        """Load model and scaler from file."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.is_fitted = True
        print(f"SVM loaded from {filepath}")


def grid_search_svm(X_train, y_train, cv_folds=5):
    """
    Grid search to find best SVM hyperparameters.

    Args:
        X_train: training features
        y_train: training labels
        cv_folds: number of cross-validation folds

    Returns:
        Best SVM model, best params, cv results
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    param_grid = {
        "kernel": ["rbf", "linear"],
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto"],
    }

    grid = GridSearchCV(
        SVC(probability=True),
        param_grid,
        cv=cv_folds,
        scoring="accuracy",
        verbose=1,
        n_jobs=-1,
    )

    grid.fit(X_scaled, y_train)

    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV accuracy: {grid.best_score_:.4f}")

    # Create and return fitted HandGestureSVM with best params
    best_svm = HandGestureSVM(
        kernel=grid.best_params_["kernel"],
        C=grid.best_params_["C"],
        gamma=grid.best_params_["gamma"],
    )
    best_svm.scaler = scaler
    best_svm.model = grid.best_estimator_
    best_svm.is_fitted = True

    return best_svm, grid.best_params_, grid.cv_results_
