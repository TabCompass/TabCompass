"""Compact tabular residual MLP following Gorishniy et al., NeurIPS 2021."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.ReLU(),
            nn.Dropout(0.1), nn.Linear(width * 2, width), nn.Dropout(0.1),
        )

    def forward(self, inputs):
        return inputs + self.branch(inputs)


def fit_network(train, y, test, task, seed, device, architecture):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 运行环境无法使用 CUDA。")
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable in the selected runtime.")
        train, test = train.astype(np.float32, copy=False), test.astype(np.float32, copy=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    classification = task == "classification"
    x = torch.as_tensor(train, dtype=torch.float32, device=device)
    if classification:
        classes, encoded = np.unique(y, return_inverse=True)
        target = torch.as_tensor(encoded, dtype=torch.long, device=device)
        outputs, loss = len(classes), nn.CrossEntropyLoss()
    else:
        center, scale = y.mean(), y.std()
        scale = scale if scale > 0 else 1.0
        target = torch.as_tensor(((y - center) / scale).astype(np.float32), dtype=torch.float32, device=device).unsqueeze(1)
        outputs, loss = 1, nn.MSELoss()

    width = 64
    if architecture == "tabm":
        from tabm import TabM
        model = TabM.make(n_num_features=train.shape[1], d_out=outputs,
                          n_blocks=2, d_block=width, k=8, dropout=0.1)
    else:
        model = nn.Sequential(
            nn.Linear(train.shape[1], width), ResidualBlock(width), ResidualBlock(width),
            nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, outputs),
        )
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(60):
        for batch in torch.randperm(len(train), generator=generator).split(128):
            idx = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            batch_out = model(x[idx])
            batch_y = target[idx]
            if architecture == "tabm":
                # Each ensemble member predicts the target independently.
                batch_y = batch_y.repeat_interleave(batch_out.shape[1], dim=0)
                batch_out = batch_out.flatten(0, 1)
            loss(batch_out, batch_y).backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        output = model(torch.as_tensor(test, dtype=torch.float32, device=device))
        if classification:
            p = torch.softmax(output, dim=-1)
            if architecture == "tabm":
                p = p.mean(dim=1)
            probabilities = p.cpu().numpy()
            predicted = classes[np.argmax(probabilities, axis=1)]
        else:
            if architecture == "tabm":
                output = output.mean(dim=1)
            predicted = output[:, 0].cpu().numpy() * scale + center
    return dict(predictions=predicted.tolist(), device=device,
                probabilities=probabilities.tolist() if classification else None,
                classes=classes.tolist() if classification else None)


if __name__ == "__main__":
    # This entry point also works in an existing PyTorch environment that has
    # no installation of tabcompass or Flask.
    work, task, seed, device, architecture = sys.argv[1:]
    with np.load(Path(work) / "data.npz", allow_pickle=False) as data:
        output = fit_network(data["train"], data["y"], data["test"], task, int(seed), device, architecture)
    (Path(work) / "resnet.json").write_text(json.dumps(output, allow_nan=False), encoding="utf-8")
