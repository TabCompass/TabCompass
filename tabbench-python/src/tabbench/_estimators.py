"""Small, shared estimator factories for evaluation, prediction and TabCUQ."""
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def _baseline(model, task, seed, n_train):
    classification = task == "classification"
    if model == "logistic_ridge":
        return LogisticRegression(max_iter=500) if classification else Ridge()
    if model == "lasso":
        return Lasso(alpha=0.1, max_iter=2000)
    if model == "elastic_net":
        return ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000)
    if model == "sklearn_mlp":
        return (MLPClassifier if classification else MLPRegressor)(hidden_layer_sizes=(64, 32),
                                                                   max_iter=300, random_state=seed)
    if model == "linear":
        return LogisticRegression(max_iter=500) if classification else LinearRegression()
    if model == "tree":
        estimator = DecisionTreeClassifier if classification else DecisionTreeRegressor
        return estimator(max_depth=5, min_samples_leaf=2, random_state=seed)
    if model == "extra_trees":
        estimator = ExtraTreesClassifier if classification else ExtraTreesRegressor
        return estimator(n_estimators=100, min_samples_leaf=2, n_jobs=1, random_state=seed)
    if model == "knn":
        estimator = KNeighborsClassifier if classification else KNeighborsRegressor
        return estimator(n_neighbors=min(15, n_train), n_jobs=1)
    if model == "kernel_svm":
        return SVC(probability=True, random_state=seed) if classification else SVR()
    if model == "random_forest":
        estimator = RandomForestClassifier if classification else RandomForestRegressor
        return estimator(n_estimators=150, min_samples_leaf=2, n_jobs=1, random_state=seed)
    if model == "boosting":
        estimator = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
        return estimator(max_iter=100, max_leaf_nodes=15, min_samples_leaf=5,
                         learning_rate=0.08, early_stopping=False, random_state=seed)
    raise ValueError(f"Unsupported model: {model}")


def booster(model, classification, seed):
    if model == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        estimator = XGBClassifier if classification else XGBRegressor
        base = dict(n_estimators=100, learning_rate=0.08, n_jobs=1, tree_method="hist", random_state=seed)
        depth_key = "max_depth"
    elif model == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        estimator = CatBoostClassifier if classification else CatBoostRegressor
        base = dict(iterations=100, learning_rate=0.08, thread_count=1, verbose=False,
                    allow_writing_files=False, random_seed=seed)
        depth_key = "depth"
    else:
        raise ValueError(f"Unsupported booster: {model}")
    return estimator, base, depth_key
