# 导出自训模型 · Importing trained models

R 和 Python 的操作相同。在「模型评估」或「独立预测」选好任务后，进入「资源库 → 模型库 → 上传自己的模型」，手动选择架构、版本或导出格式。系统不会通过文件名推断训练时用的架构、预处理或依赖。

### 微调的基础模型

选择对应的基础模型。缺少依赖或原版配置时，点击「检查并准备原版模型」，确认运行环境和授权要求。要求自行获取的文件需要从发布方取得并导入。TabDPT 1.3 已内置配置，仅需准备运行环境。微调权重不会写入原版目录。

在训练环境中安装 safetensors，合并增量权重后导出完整参数。下例适用于参数名、形状、类型与原版完全一致的模型。部分包装器会修改键名，需导出底层网络并保留必要缓冲区。仅包含 LoRA 参数的文件、模型代码、依赖清单和 pickle 检查点均不接受。

```python
from safetensors.torch import save_file
state = model.state_dict()
save_file({k: v.detach().cpu().contiguous().clone() for k, v in state.items()},
          "fine-tuned.safetensors")
```

选择文件，点击「验证并导入」，再加入评估或独立预测。上限 1,536 MiB，TabDPT 1.3 要求 float32 且不超过 270 MB。每个架构保留一个当前选项，重启后需重选文件。请仅使用获准使用的权重和未参与训练的数据。若改变了模型结构、预处理或输出定义，请用 ONNX。新导入项不用于 TabCUQ。

### 完整推理图与数值模型

其他架构用「自训 FM（ONNX）」导入含推理图和权重的单个文件，最大 512 MiB。图接收原始数值特征，特征顺序由元数据指定，训练时的预处理应包含在图中。模型在 CPU 上推理。分类输出名为 `probabilities` 的概率矩阵，回归输出名为 `predictions` 的一维向量或单列矩阵。批大小使用动态维度。直接推理图接收 `x`。上下文推理图还接收 `x_train` 和一维 `y_train`。特征是 float32，回归标签是 float32，分类标签是从 0 开始的 int64 类别编号。

下面以 PyTorch 直接推理分类器为例。`trained_predictor` 是你已训练好的推理模块，返回按 `classes` 排列的概率。模型如返回 logits，可在导出包装层中先做 softmax。将示例列名和标签替换为你的实际取值。

```python
import torch
from tabcompass.custom_fm import label_onnx

features, classes = ["age", "income"], ["no", "yes"]
torch.onnx.export(
    trained_predictor.cpu().eval(), (torch.zeros(2, len(features)),), "trained.onnx",
    input_names=["x"], output_names=["probabilities"], opset_version=17,
    dynamic_axes={"x": {0: "rows"}, "probabilities": {0: "rows"}},
    dynamo=False, external_data=False,
)
label_onnx("trained.onnx", "my-fm.onnx", task="classification",
           features=features, classes=classes)
```

上下文模型可给 `x_train`、`y_train` 的第一维命名为 `train_rows`，给 `x` 和输出的第一维命名为 `test_rows`。评测只将本轮训练行及其标签传入上下文。上下文分类省略 `classes` 时，训练标签转为字符串并按升序编码。

一份上下文模型可用于不同列数及领域的数据集。导出时将 `x` 和 `x_train` 的列维也声明为动态，再调用 `label_onnx("trained.onnx", "cross-table.onnx", task="regression")`，省略 `features`。此时输入采用工作台统一的训练集编码，包括中位数填补、类别编码、去除常数列和标准化。指定 `features` 的模型继续接收对应顺序的原始数值列。

```python
from tabcompass import run_benchmark

out = run_benchmark(data, "outcome", "classification",
                    models=["custom_fm", "xgboost", "catboost"],
                    model_options={"custom_fm": {"weights_path": "my-fm.onnx"}},
                    tune="auto", stacking="auto", progress_callback=print)
```

这个示例还需要先在模型库中准备 XGBoost 和 CatBoost。已训练的权重不会在每次验证时重新训练。若训练时已经使用验证或测试样本，折外预测也无法消除由此产生的数据泄漏。

对于在独立训练数据上拟合的 scikit-learn MLP 或线性模型，可将网络系数、类别和受支持的预处理参数导出为 TabCompass NPZ。输入应为具有唯一列名的数值特征。用训练时的列名匹配测试数据。在「上传自己的模型」中导入文件后，评测直接运行已有权重。

```python
from tabcompass import export_custom_mlp

# fitted_pipeline is an already fitted sklearn estimator or supported pipeline.
# Supported preprocessing includes median imputation and StandardScaler.
export_custom_mlp(fitted_pipeline, "my-network.npz")
```

含目标泄漏的权重可能得到虚高分数。请使用独立测试数据，并记录原模型的训练范围。


## Using a trained model

Select the task in Evaluation or Prediction. In **Library → Models → Import your model**, choose the exact architecture and release or the export format. Use **Check and set up base model** for the matching runtime and configuration. Obtain restricted originals directly from their publisher. TabDPT 1.3 includes its configuration and only requires a compatible runtime.

For a fine-tune, merge any adapters and use the safetensors export above in your training environment. Include every tensor and buffer under its original name, shape and dtype. The limit is 1,536 MiB, or 270 MB for float32 TabDPT 1.3. Select **Validate and import**. This adds a separate entry for evaluation and prediction without overwriting the original. Each architecture has one active import. Reconnect it after restarting. Use only authorized files. Custom weights cannot be used for TabCUQ.

For a different architecture, changed preprocessing or a changed output contract, provide one compatible ONNX file up to 512 MiB with embedded weights, graph, preprocessing and task metadata. Install and test ONNX Runtime when prompted. The NPZ option accepts only the supported scikit-learn models exported above (32 MiB limit). Do not submit code, environment files, pickle checkpoints or unmerged adapters.

An ONNX graph accepts float32 input named `x`. A context-aware graph also accepts `x_train` and a one-dimensional `y_train` (float32 for regression or zero-based int64 labels for classification). Use a dynamic batch dimension. Return a matrix of class probabilities named `probabilities` or a vector or one-column matrix named `predictions`. Use the labeling helper to record feature order and class labels. Avoid any overlap of the original training data with validation and test observations.