"""Third-party imports stay inside the selected model's isolated Python environment."""
from pathlib import Path
import sys

import numpy as np


def fit_predict(estimator, train, y, test, classification, **kwargs):
    estimator.fit(train, y, **kwargs)
    if not classification:
        return estimator.predict(test)
    result = estimator.predict_proba(test)
    classes = getattr(estimator, "classes_", np.unique(y))
    if sorted(classes) != np.unique(y).tolist():
        raise ValueError("The estimator returned an inconsistent class vocabulary.")
    return np.asarray(result)[:, np.argsort(classes)]


def classical(model, cls, seed, n_classes, *, tabcuq=False):
    if model == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        return (LGBMClassifier if cls else LGBMRegressor)(random_state=seed, n_jobs=1, verbosity=-1)
    if model == "ngboost":
        from ngboost import NGBClassifier, NGBRegressor
        from ngboost.distns import k_categorical
        opts = dict(n_estimators=100, random_state=seed, verbose=False)
        return NGBClassifier(Dist=k_categorical(n_classes), **opts) if cls else NGBRegressor(**opts)
    from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
    # TabCUQ refits the same model for all 5 folds and every bootstrap draw.
    # Use a fixed, documented additive profile for these repeated regressions.
    if tabcuq and not cls:
        return ExplainableBoostingRegressor(random_state=seed, n_jobs=1, interactions=0,
                                           outer_bags=2, max_rounds=300)
    return (ExplainableBoostingClassifier if cls else ExplainableBoostingRegressor)(random_state=seed, n_jobs=1)


def torch_network(model, device, seed, train, y, test, cls, assets):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    outputs = len(np.unique(y)) if cls else 1
    if model == "node":
        from pytorch_tabular.models.node.architecture_blocks import DenseODSTBlock
        net = DenseODSTBlock(train.shape[1], 16, 2, tree_output_dim=outputs, depth=4)
    else:
        if assets["implementation"] not in sys.path:
            sys.path.insert(0, assets["implementation"])
        from saint_upstream.pretrainmodel import SAINT
        net = SAINT(categories=(1,), num_continuous=train.shape[1], dim=16, depth=1, heads=4,
                    attentiontype="colrow", mlp_hidden_mults=(), y_dim=outputs)
    net.to(device)
    def forward(x):
        if model == "node":
            return net(x).mean(dim=1)
        # The author’s supervised head uses the CLS token following column and row attention.
        token = net.embeds(torch.zeros((len(x), 1), dtype=torch.long, device=x.device))
        numeric = torch.stack([layer(x[:, i]) for i, layer in enumerate(net.simple_MLP)], dim=1)
        return net.mlpfory(net.transformer(token, numeric)[:, 0])
    x = torch.as_tensor(train, device=device)
    center, scale = (0, 1) if cls else (y.mean(), max(y.std(), 1e-8))
    target = torch.as_tensor(y if cls else ((y - center) / scale)[:, None],
                             dtype=torch.long if cls else torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    loss = nn.CrossEntropyLoss() if cls else nn.MSELoss()
    for _ in range(15):
        for idx in torch.randperm(len(x), device=device).split(64):
            opt.zero_grad()
            loss(forward(x[idx]), target[idx]).backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        out = torch.cat([forward(batch) for batch in torch.as_tensor(test, device=device).split(64)])
        return (out.softmax(-1) if cls else out * float(scale) + float(center)).cpu().numpy()


def forest(assets, device, train, y, test):
    """Pre-norm adapter for the author's pinned HF release, not the Drive file."""
    import torch
    from torch import nn
    from torch.nn.functional import gelu

    k, p = len(np.unique(y)), train.shape[1]
    if p > 100 or k > 10:
        raise ValueError("TabForestPFN supports up to 100 encoded features and 10 classes.")

    # The newer weights include a trained final normalization. The old upstream
    # post-norm forward is incompatible. Require an exact match for every tensor.
    dim = 512
    net = nn.Module()
    net.x_embedding = nn.ModuleDict({"x_embedding": nn.Linear(100, dim)})
    net.y_embedding = nn.ModuleDict({"y_embedding": nn.Linear(1, dim)})
    net.layers = nn.ModuleList(nn.ModuleDict({
        "layer_norm1": nn.LayerNorm(dim),
        "attention": nn.ModuleDict({"att": nn.MultiheadAttention(dim, 4, batch_first=True)}),
        "layer_norm2": nn.LayerNorm(dim),
        "linear1": nn.Linear(dim, 4 * dim),
        "linear2": nn.Linear(4 * dim, dim),
    }) for _ in range(12))
    net.final_layer_norm = nn.LayerNorm(dim)
    net.final_layer1 = nn.Linear(dim, 4 * dim)
    net.final_layer2 = nn.Linear(4 * dim, 10)
    net.load_state_dict(torch.load(assets["file"], weights_only=True, map_location="cpu"), strict=True)
    net.to(device).eval()

    # Only the context sets the scale. Query rows never attend to one another.
    center, scale = train.mean(0), train.std(0)
    scale[scale < 1e-6] = 1
    def embed(x):
        z = np.clip((x - center) / scale, -10, 10) * (100 / max(p, 1)) ** 0.5
        features = torch.as_tensor(z, dtype=torch.float32, device=device)
        return net.x_embedding.x_embedding(nn.functional.pad(features, (0, 100 - p)))[None]

    with torch.inference_mode():
        labels = torch.as_tensor(y, dtype=torch.float32, device=device).reshape(1, -1, 1)
        context = embed(train) + net.y_embedding.y_embedding(labels)
        # Reuse support keys across query batches and bound attention memory.
        keys = []
        def block(layer, x, support):
            q = layer.layer_norm1(x)
            x = x + layer.attention.att(q, support, support, need_weights=False)[0]
            return x + layer.linear2(gelu(layer.linear1(layer.layer_norm2(x))))
        for layer in net.layers:
            keys.append(layer.layer_norm1(context))
            context = block(layer, context, keys[-1])
        outputs = []
        for start in range(0, len(test), 128):
            x = embed(test[start:start + 128])
            for layer, support in zip(net.layers, keys):
                x = block(layer, x, support)
            logits = net.final_layer2(gelu(net.final_layer1(net.final_layer_norm(x))))
            outputs.append(logits[0, :, :k].softmax(-1).cpu())
        return torch.cat(outputs).numpy()


def predict(job, train, y, test, work):
    model, task, assets = job["model"], job["task"], job["assets"]
    device, seed = job["device"], job["seed"]
    cls = task == "classification"
    if model in ("ngboost", "lightgbm", "ebm"):
        fit = classical(model, cls, seed, len(np.unique(y)) if cls else 0, tabcuq=job.get("tabcuq", False))
        return fit_predict(fit, train, y, test, cls)
    if model == "tabforestpfn":
        return forest(assets, device, train, y, test)
    if model in ("node", "saint"):
        return torch_network(model, device, seed, train, y, test, cls, assets)
    if model == "tabicl":
        from _foundation_worker import _estimator
        fit = _estimator(model, task, Path(assets["file"]), device, seed)
        if not cls and job.get("levels"):
            fit.fit(train, y)
            out = fit.predict(test, output_type=["mean", "quantiles"], alphas=job["levels"])
            return out["mean"], out["quantiles"]
        return fit_predict(fit, train, y, test, cls)
    if model in ("kumo", "kumo_medium", "kumo_large"):
        if __package__:
            from .kumo import _predict_local
        else:  # Standalone catalog worker, including the R runtime.
            from kumo import _predict_local
        levels = job.get("levels") or ()
        values, quantiles = _predict_local(train, y, test, task, "small" if model == "kumo" else model.removeprefix("kumo_"),
                                          assets["file"], device, seed, levels)
        return (values, quantiles) if levels else values
    if model in ("tabpfn_v2", "tabpfn_2_5", "tabpfn_2_6", "tabpfn_3", "tabpfn_3_5", "tabpfn_3_5_fast"):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        fit = (TabPFNClassifier if cls else TabPFNRegressor)(model_path=assets["file"], device=device,
                                                           n_estimators=1, random_state=seed)
        if not cls and job.get("levels"):
            fit.fit(train, y)
            output = fit.predict(test, output_type="main", quantiles=job["levels"])
            return output["mean"], np.column_stack(output["quantiles"])
    elif model == "lightpfn_2":
        from lightpfn import LightPFNClassifier, LightPFNRegressor
        checkpoint = Path(assets["root"]) / ("classifier" if cls else "regressor")
        fit = (LightPFNClassifier if cls else LightPFNRegressor)(
            checkpoint=str(checkpoint), local_files_only=True, device=device, random_state=seed)
    elif model == "tabsil_1_5":
        from tabsil import TabSilClassifier, TabSilRegressor
        fit = (TabSilClassifier if cls else TabSilRegressor)(
            model=Path(assets["root"]), device=device, random_state=seed)
    elif model == "causilo_1_5":
        from causilo import CausiloClassifier, CausiloRegressor
        checkpoint = Path(assets["root"]) / ("classifier" if cls else "regressor")
        fit = (CausiloClassifier if cls else CausiloRegressor)(
            checkpoint_path=str(checkpoint), model_version="1.5", mode="default", device=device, random_state=seed)
    elif model == "firepfn":
        if not cls:
            raise ValueError("FirePFN supports classification only.")
        if device != "cuda" or sys.platform != "linux":
            raise ValueError("FirePFN requires Linux and an NVIDIA GPU with CUDA.")
        if __package__:
            from ._fire_build import activate
        else:
            from _fire_build import activate
        activate()
        from firepfn import FirePFNClassifier
        fit = FirePFNClassifier(model_path=assets["file"], device=device, random_state=seed)
    elif model in ("realmlp", "rtdl_resnet", "ft_transformer", "tabr"):
        import pytabkit
        prefix = {"realmlp": "RealMLP_TD", "rtdl_resnet": "Resnet_RTDL_D", "ft_transformer": "FTT_D", "tabr": "TabR_S_D"}[model]
        fit = getattr(pytabkit, prefix + ("_Classifier" if cls else "_Regressor"))(
            device=device, random_state=seed, n_cv=1, n_refit=0, n_threads=1)
    elif model == "tabnet":
        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
        fit = (TabNetClassifier if cls else TabNetRegressor)(device_name=device, seed=seed, verbose=0)
        batch = min(len(train), 128)
        return fit_predict(fit, train, y if cls else y.astype("float32")[:, None], test, cls,
                           max_epochs=15, batch_size=batch, virtual_batch_size=batch, drop_last=len(train) % batch == 1)
    else:
        import pandas as pd
        if not isinstance(train, pd.DataFrame):
            cols = [f"x{i}" for i in range(train.shape[1])]
            train, test = pd.DataFrame(train, columns=cols), pd.DataFrame(test, columns=cols)
        y = pd.Series(y, name=job.get("target_name", "target"), index=train.index)
        if model == "tabpfnmix_1_0":
            from autogluon.tabular import TabularPredictor
            kind = ("binary" if y.nunique() == 2 else "multiclass") if cls else "regression"
            fit = TabularPredictor(label="target", problem_type=kind, path=str(work / "ag"), verbosity=0)
            opts = {"model_path_classifier": assets["root"], "model_path_regressor": assets["root"],
                    "n_ensembles": 1, "max_epochs": 0}
            fit.fit(train.assign(target=y), hyperparameters={"TABPFNMIX": [opts]}, num_cpus=1,
                    num_gpus=int(device == "cuda"), fit_weighted_ensemble=False)
            return fit.predict_proba(test).loc[:, sorted(y.unique())].to_numpy() if cls else fit.predict(test)
        if model == "mitra_v2":
            from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier, MitraRegressor
            if not cls and not getattr(MitraRegressor, "_tabcompass_patched", False):
                sys.path.insert(0, assets["implementation"])
                from mitra_upstream.patches import install_reg_ce_patches
                install_reg_ce_patches(n_bins=1000)
                MitraRegressor._tabcompass_patched = True
            fit = (MitraClassifier if cls else MitraRegressor)(device=device, n_estimators=1, fine_tune=False,
                                                              hf_model=assets["root"])
        elif model == "sap_rpt_1_oss":
            from sap_rpt_oss import SAP_RPT_OSS_Classifier, SAP_RPT_OSS_Regressor
            fit = (SAP_RPT_OSS_Classifier if cls else SAP_RPT_OSS_Regressor)(bagging=1)
        else:
            raise ValueError("Unsupported model: " + model)
    return fit_predict(fit, train, y, test, cls)
