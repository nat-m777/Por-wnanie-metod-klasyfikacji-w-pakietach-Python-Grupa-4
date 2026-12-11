import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score, ConfusionMatrixDisplay
)


class UniversalXGBoostTrainer:
    def __init__(self, dataset_name, random_state=42):
        self.dataset_name = dataset_name
        self.random_state = random_state
        self.best_params = None
        self.model = None

    def _get_scale_pos_weight(self, y_train):
        """Automatycznie wylicza wagę dla niezbalansowanych klas (np. SMS Spam: ~6.5)."""
        neg, pos = np.bincount(y_train)
        return neg / pos

    def tune_hyperparameters(self, X_train, y_train, n_iter=15):
        """Kryterium 5: Strojenie hiperparametrów wyłącznie na zbiorze treningowym."""
        scale_weight = self._get_scale_pos_weight(y_train)

        base_xgb = XGBClassifier(
            random_state=self.random_state,
            eval_metric="logloss",
            scale_pos_weight=scale_weight,
            n_jobs=-1
        )

        param_dist = {
            "max_depth": [3, 4, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "n_estimators": [100, 200, 300],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
            "reg_alpha": [0, 0.1, 1.0],
            "reg_lambda": [1.0, 2.0, 5.0]
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        search = RandomizedSearchCV(
            estimator=base_xgb,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            random_state=self.random_state,
            n_jobs=-1
        )

        search.fit(X_train, y_train)
        self.best_params = search.best_params_
        print(f"[{self.dataset_name}] Najlepsze parametry (CV F1 = {search.best_score_:.4f}):")
        print(self.best_params)
        return self.best_params

    def cross_validate_model(self, X_train, y_train):
        """Kryterium 6: Walidacja krzyżowa 5-fold na zbiorze treningowym."""
        params = self.best_params or {"max_depth": 4, "learning_rate": 0.1, "n_estimators": 200}
        scale_weight = self._get_scale_pos_weight(y_train)

        model_cv = XGBClassifier(
            **params,
            random_state=self.random_state,
            eval_metric="logloss",
            scale_pos_weight=scale_weight,
            n_jobs=-1
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        scores = cross_validate(
            model_cv, X_train, y_train, cv=cv,
            scoring=["accuracy", "f1", "precision", "recall", "roc_auc"]
        )

        print(f"\n[{self.dataset_name}] Wyniki 5-Fold Cross-Validation (Train):")
        results = {}
        for metric in ["test_accuracy", "test_f1", "test_precision", "test_recall", "test_roc_auc"]:
            name = metric.replace("test_", "").upper()
            mean_val = scores[metric].mean()
            std_val = scores[metric].std()
            results[name] = (mean_val, std_val)
            print(f"  {name}: {mean_val:.4f} (+/- {std_val:.4f})")
        return results

    def train_with_early_stopping(self, X_train, y_train, X_val, y_val):
        """Kryterium 5: Trening finalnego modelu z Early Stopping na zbiorze walidacyjnym."""
        params = self.best_params.copy() if self.best_params else {"max_depth": 4, "learning_rate": 0.05}
        params["n_estimators"] = 1000
        scale_weight = self._get_scale_pos_weight(y_train)

        self.model = XGBClassifier(
            **params,
            random_state=self.random_state,
            eval_metric="logloss",
            early_stopping_rounds=30,
            scale_pos_weight=scale_weight,
            n_jobs=-1
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=False
        )
        print(f"\n[{self.dataset_name}] Trening zatrzymany na iteracji (best_iteration): {self.model.best_iteration}")

    def plot_feature_importance(self, feature_names, top_n=15):
        """Rysuje wykres top N najważniejszych cech dla modelu."""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        top_features = [feature_names[i] for i in indices]
        top_scores = importances[indices]

        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_scores, y=top_features, palette="viridis")
        plt.title(f"Top {top_n} najważniejszych cech - XGBoost ({self.dataset_name})")
        plt.xlabel("Ważność cechy (Feature Importance)")
        plt.tight_layout()
        plt.show()

    def evaluate_and_analyze_errors(self, X_test, y_test, raw_X_test=None, top_errors=5):
        """Kryterium 6 & 7: Ewaluacja na TEST + Macierz pomyłek + Analiza błędów."""
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]

        print(f"\n=== [{self.dataset_name}] WYNIKI NA ZBIORZE TESTOWYM ===")
        print(classification_report(y_test, y_pred, digits=4))
        auc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)
        print(f"F1-Score: {f1:.4f} | ROC-AUC Score: {auc:.4f}")

        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap="Blues")
        plt.title(f"Macierz pomyłek - XGBoost ({self.dataset_name})")
        plt.show()

        y_test_arr = np.array(y_test)
        misclassified_idx = np.where(y_pred != y_test_arr)[0]
        print(f"\nLiczba błędnych klasyfikacji: {len(misclassified_idx)} / {len(y_test_arr)}")

        if raw_X_test is not None and len(misclassified_idx) > 0:
            print(f"\nPrzykładowe {min(top_errors, len(misclassified_idx))} błędne predykcje do raportu:")
            raw_df = pd.DataFrame(raw_X_test).reset_index(drop=True)
            for idx in misclassified_idx[:top_errors]:
                print(f"--- Wiersz #{idx} | Prawda: {y_test_arr[idx]} | Predykcja: {y_pred[idx]} (Prawdop. klasy 1: {y_proba[idx]:.3f}) ---")
                print(raw_df.iloc[idx].to_dict())

        return {"f1": f1, "roc_auc": auc}