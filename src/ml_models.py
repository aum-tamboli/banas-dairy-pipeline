#!/usr/bin/env python3
"""
Fast, exact, vectorized NumPy implementations of 4 tabular regression algorithms
for the Banas-III Golden Batch ML Benchmark:
  1. RidgeRegressor (L2 linear model with standardized features)
  2. DecisionTreeRegressor (CART variance-reduction with L2 leaf smoothing & rule extraction)
  3. RandomForestRegressor (bagged trees + feature subsampling)
  4. GradientBoostingRegressor (XGBoost-style Newton/residual boosting with shrinkage & subsampling)
"""
import numpy as np


class StandardImputerScaler:
    def __init__(self):
        self.medians_ = None
        self.means_ = None
        self.stds_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        X_imp = np.where(np.isnan(X), self.medians_, X)
        self.means_ = X_imp.mean(axis=0)
        self.stds_ = X_imp.std(axis=0)
        self.stds_ = np.where(self.stds_ < 1e-9, 1.0, self.stds_)
        return self

    def impute(self, X):
        X = np.asarray(X, dtype=float)
        return np.where(np.isnan(X), self.medians_, X)

    def transform(self, X):
        X_imp = self.impute(X)
        return (X_imp - self.means_) / self.stds_


class RidgeRegressor:
    def __init__(self, alpha=10.0):
        self.alpha = alpha
        self.scaler = StandardImputerScaler()
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        Xs = self.scaler.fit(X).transform(X)
        y = np.asarray(y, dtype=float)
        self.intercept_ = float(y.mean())
        yc = y - self.intercept_
        p = Xs.shape[1]
        A = Xs.T @ Xs + self.alpha * np.eye(p)
        self.coef_ = np.linalg.solve(A, Xs.T @ yc)
        return self

    def predict(self, X):
        Xs = self.scaler.transform(X)
        return self.intercept_ + Xs @ self.coef_


class CARTNode:
    __slots__ = ("feat", "thresh", "left", "right", "value", "n", "gain")

    def __init__(self, value, n, feat=-1, thresh=0.0, left=None, right=None, gain=0.0):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.value = value
        self.n = n
        self.gain = gain


class DecisionTreeRegressor:
    def __init__(
        self,
        max_depth=4,
        min_samples_leaf=15,
        max_features=None,
        l2_leaf=1.0,
        n_bins=48,
        random_state=42,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.l2_leaf = l2_leaf
        self.n_bins = n_bins
        self.rng = np.random.default_rng(random_state)
        self.imputer = StandardImputerScaler()
        self.root_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        Xi = self.imputer.fit(X).impute(X)
        y = np.asarray(y, dtype=float)
        n, p = Xi.shape
        self.feature_importances_ = np.zeros(p, dtype=float)

        # Precompute candidate thresholds per feature
        qs = np.linspace(0.04, 0.96, self.n_bins)
        self._thresholds = [np.unique(np.quantile(Xi[:, j], qs)) for j in range(p)]

        self.root_ = self._build(Xi, y, depth=0)
        tot = self.feature_importances_.sum()
        if tot > 0:
            self.feature_importances_ /= tot
        return self

    def _leaf_val(self, y):
        # L2 regularized leaf value toward 0 when fitting residuals, or exact mean if standalone
        if self.l2_leaf <= 0:
            return float(y.mean())
        # Keep unbiased mean for standalone trees, shrink slightly for tiny leaves
        return float(y.sum() / (len(y) + self.l2_leaf))

    def _build(self, X, y, depth):
        n, p = X.shape
        val = float(y.mean()) if depth == 0 and self.l2_leaf == 0 else (
            float(y.mean()) if not getattr(self, "_is_boosting", False) else float(y.sum() / (n + self.l2_leaf))
        )
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return CARTNode(val, n)

        y_sum = float(y.sum())
        parent_score = (y_sum * y_sum) / (n + (self.l2_leaf if getattr(self, "_is_boosting", False) else 0.0))

        if self.max_features is None or self.max_features >= p:
            feat_idx = np.arange(p)
        else:
            k = max(1, int(self.max_features))
            feat_idx = self.rng.choice(p, size=k, replace=False)

        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0
        reg = self.l2_leaf if getattr(self, "_is_boosting", False) else 0.0

        for j in feat_idx:
            ths = self._thresholds[j]
            if len(ths) == 0:
                continue
            col = X[:, j][:, None]  # (n, 1)
            mask_l = col <= ths[None, :]  # (n, B)
            n_l = mask_l.sum(axis=0)
            n_r = n - n_l
            valid = (n_l >= self.min_samples_leaf) & (n_r >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            sum_l = (mask_l[:, valid].T @ y)
            n_lv = n_l[valid]
            n_rv = n_r[valid]
            sum_r = y_sum - sum_l
            gains = (sum_l * sum_l) / (n_lv + reg) + (sum_r * sum_r) / (n_rv + reg) - parent_score
            idx_max = int(np.argmax(gains))
            if gains[idx_max] > best_gain:
                best_gain = float(gains[idx_max])
                best_feat = int(j)
                best_thresh = float(ths[valid][idx_max])

        if best_feat == -1 or best_gain <= 1e-12:
            return CARTNode(val, n)

        self.feature_importances_[best_feat] += best_gain
        left_mask = X[:, best_feat] <= best_thresh
        left_node = self._build(X[left_mask], y[left_mask], depth + 1)
        right_node = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return CARTNode(val, n, feat=best_feat, thresh=best_thresh, left=left_node, right=right_node, gain=best_gain)

    def _pred_node(self, node, X):
        if node.feat == -1:
            return np.full(X.shape[0], node.value, dtype=float)
        out = np.empty(X.shape[0], dtype=float)
        m = X[:, node.feat] <= node.thresh
        if np.any(m):
            out[m] = self._pred_node(node.left, X[m])
        if np.any(~m):
            out[~m] = self._pred_node(node.right, X[~m])
        return out

    def predict(self, X):
        Xi = self.imputer.impute(X)
        return self._pred_node(self.root_, Xi)

    def export_rules(self, feature_names):
        rules = []

        def walk(node, conds):
            if node.feat == -1:
                rules.append({"conditions": list(conds), "prediction": round(node.value, 4), "samples": int(node.n)})
                return
            fname = feature_names[node.feat]
            walk(node.left, conds + [f"{fname} <= {node.thresh:.2f}"])
            walk(node.right, conds + [f"{fname} > {node.thresh:.2f}"])

        walk(self.root_, [])
        rules.sort(key=lambda r: r["prediction"], reverse=True)
        return rules


class RandomForestRegressor:
    def __init__(self, n_estimators=80, max_depth=6, min_samples_leaf=10, max_features_frac=0.65, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features_frac = max_features_frac
        self.random_state = random_state
        self.imputer = StandardImputerScaler()
        self.trees_ = []
        self.feature_importances_ = None

    def fit(self, X, y):
        Xi = self.imputer.fit(X).impute(X)
        y = np.asarray(y, dtype=float)
        n, p = Xi.shape
        mf = max(2, int(round(p * self.max_features_frac)))
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        fi = np.zeros(p, dtype=float)

        for i in range(self.n_estimators):
            boot = rng.integers(0, n, size=n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=mf,
                l2_leaf=0.0,
                random_state=int(rng.integers(0, 1_000_000)),
            )
            tree.fit(Xi[boot], y[boot])
            self.trees_.append(tree)
            fi += tree.feature_importances_

        self.feature_importances_ = fi / max(1e-12, fi.sum())
        return self

    def predict(self, X):
        Xi = self.imputer.impute(X)
        preds = np.column_stack([t.predict(Xi) for t in self.trees_])
        return preds.mean(axis=1)


class GradientBoostingRegressor:
    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=14,
        subsample=0.8,
        max_features_frac=0.75,
        l2_leaf=5.0,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features_frac = max_features_frac
        self.l2_leaf = l2_leaf
        self.random_state = random_state
        self.imputer = StandardImputerScaler()
        self.base_score_ = 0.0
        self.trees_ = []
        self.feature_importances_ = None

    def fit(self, X, y):
        Xi = self.imputer.fit(X).impute(X)
        y = np.asarray(y, dtype=float)
        n, p = Xi.shape
        mf = max(2, int(round(p * self.max_features_frac)))
        rng = np.random.default_rng(self.random_state)

        self.base_score_ = float(y.mean())
        pred = np.full(n, self.base_score_, dtype=float)
        self.trees_ = []
        fi = np.zeros(p, dtype=float)

        sub_n = max(2 * self.min_samples_leaf, int(round(n * self.subsample)))
        for _ in range(self.n_estimators):
            resid = y - pred
            idx = rng.choice(n, size=sub_n, replace=False) if sub_n < n else np.arange(n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=mf,
                l2_leaf=self.l2_leaf,
                random_state=int(rng.integers(0, 1_000_000)),
            )
            tree._is_boosting = True
            tree.fit(Xi[idx], resid[idx])
            pred += self.learning_rate * tree.predict(Xi)
            self.trees_.append(tree)
            fi += tree.feature_importances_

        self.feature_importances_ = fi / max(1e-12, fi.sum())
        return self

    def predict(self, X):
        Xi = self.imputer.impute(X)
        out = np.full(Xi.shape[0], self.base_score_, dtype=float)
        for t in self.trees_:
            out += self.learning_rate * t.predict(Xi)
        return out
