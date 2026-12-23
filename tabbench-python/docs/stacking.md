# Linear stacking · 线性堆叠

[中文说明](#中文说明) · [English methods](#english-methods) · [Python and R](#python-and-r)

## 中文说明

线性堆叠使用训练集内部的验证结果，估计不同模型的组合权重。从 0.14.1 开始，参与拟合的每个模型权重至少为 0.000001，权重之和为 1。这个下限对应 0.0001%，允许贡献很小的成员接近零。复用历史实验仍保留原权重。相关性很高的模型可能相互替代，单项权重不能解释为模型质量或因果效应。

例如，选择四个模型后，回归堆叠从四列折外点预测学习四个系数，并为各分位点估计截距。同一轮的所有测试行使用同一组系数。一个模型擅长某些行，另一个模型擅长其他行，不能保证固定权重的组合总能获胜。组合效果还取决于各模型的误差能否相互抵消、折外样本是否充足、训练目标与主指标是否一致。作为对照，等权集成为四个模型各分配 25%，直接平均点预测或分类概率。

| 选项 | 参与组合的模型 | 结果标识 |
| --- | --- | --- |
| `traditional` | 传统方法 | `stack_traditional` |
| `foundation` | 表格基础模型 | `stack_foundation` |
| `all` | 所选的传统方法、神经网络及基础模型 | `stack_all` |

使用 `stacking="auto"` 可自动选择具有至少两个合格成员的组合。相同的候选集合只计算一次。指定多个组合时，所有组合共享成员的折外预测，各自估计权重。组合成员均来自用户选择的基础模型，另一个堆叠结果不会再次作为输入。分类中的两个等价逻辑回归入口只计一次。

每个外层训练集内部最多划分三折。分类任务通常按类别分层，分组任务将同一组的记录放在一起，按时间或取值顺序划分的任务保持原有外推方向。每个内层模型只使用本折训练部分进行预处理、拟合及可用的调参。将内层验证部分的预测拼接后估计组合权重。最终使用整个外层训练集拟合的成员预测外层测试集，保持组合参数不变。测试集上的表现用于比较。上传预训练模型时，请自行确认其训练过程没有使用测试数据或当前的验证结果。

- **分类**使用交叉熵估计一组共享权重。各类别的最终概率是成员模型概率的加权平均。最大概率对应预测类别。
- **回归**对 0.5% 至 99.5% 的 199 个分位点等权计算平均分位数损失。所有分位点共享一组成员权重，每个分位点有独立截距。点预测为中位数。成员输入为点预测，即使成员本身也能预测分位数。
- **区间解读** 在同一折内，名义覆盖率相同的预测区间等宽。实际误差随特征变化时，部分人群的区间可能偏宽或偏窄。应检查测试集覆盖率和区间宽度。对新数据的覆盖率没有保证。均值曲线的置信区间请参阅单独的统计推断功能。

在 `folds` 的 `stacking` 中可查看每一折的成员、权重、截距、估计目标、折外样本量和剔除记录。训练损失 `loss` 用于检查权重估计过程。比较模型时请使用外层测试评分。若根据测试结果选择了模型，正式报告泛化性能宜另设独立验证数据。

## English methods

TabCompass fits a convex combination of base learners using predictions made on held-out rows within each outer training set. This follows the cross-validated stacking principle described by [van der Laan, Polley and Hubbard (2007)](https://pubmed.ncbi.nlm.nih.gov/17910531/). Eligible scopes are traditional methods, foundation models, or all selected base learners including neural networks. Each scope requires at least two distinct successful members. Automatic mode omits duplicate candidate sets. The two equivalent logistic regression entries count once in classification.

Each outer training set provides up to three inner folds. The inner splits preserve the group boundary or direction of extrapolation when applicable. In an ordered split the initial training block has no out-of-fold predictions. Preprocessing and any inner hyperparameter selection use the fitting portion of the corresponding fold. The scopes share the resulting out-of-fold predictions. Each outer test row receives predictions from the full outer training fits, combined with the frozen weights and intercepts. For externally fitted models, users are responsible for ruling out overlap with the validation and test data.

Since 0.14.1 each fitted weight is at least 0.000001 (0.0001%) and weights sum to one. A strictly open constraint could have an unattainable minimum. For m members and a lower bound a, the optimizer uses w = a + (1 − m a) u, where u is a simplex vector. This enforces the bound throughout fitting. Saved plans from earlier versions retain their original weights.

For four regression members, four columns of out-of-fold predictions yield four coefficients and one intercept per quantile. Every test row in a split shares the coefficients. A different member may be best on each row, yet the stack may lose to a single member on average. Error correlation, estimation noise and a mismatch between training loss and ranking metric can all matter. An equal-weight ensemble provides a comparison with fixed 25% shares and no estimated intercept. In classification it averages aligned class probabilities before choosing the predicted class.

### Classification

For each row, form a vector of the probabilities that the members assigned to the observed class. Minimize the mean negative log of the weighted sum of these probabilities. For numerical stability each observed-class probability is floored at double-precision machine epsilon during optimization. At prediction time, apply the fitted weights to every aligned class column and select the class with the highest combined probability.

### Regression

The objective is a simplex-constrained adaptation of [composite quantile regression by Zou and Yuan (2008)](https://doi.org/10.1214/07-AOS507). Each member supplies a point prediction. The combiner minimizes mean pinball loss over the out-of-fold rows and the 199 equally weighted levels from 0.005 to 0.995, spaced by 0.005. With residual `r = observed − predicted quantile`, pinball loss is `max(τ × r, (τ − 1) × r)`.

The model uses the same weights at every level. Each quantile prediction is the weighted sum of the point predictions plus a level-specific intercept. Given the weights, an optimal intercept is the empirical quantile of the out-of-fold residuals. If the number of observations times the quantile level is an integer, TabCompass uses the midpoint of the two adjacent order statistics. The point estimate is the median. Member-specific quantile forecasts are evaluated separately.

The ordered intercepts yield noncrossing quantiles. The resulting prediction intervals have the same width at a given level within each outer fold. This restriction can understate or overstate uncertainty in subgroups with different error scales. Check held-out coverage alongside width. The method provides no coverage guarantee for new cases. Confidence intervals for a mean function are a separate inference task.

### Optimization and interpretation

The implementation profiles out the regression intercepts and evaluates the objective using ordered residuals. The mean pinball loss is then a weighted sum of the ordered residuals. Every permutation provides a linear lower bound. A small linear program uses these bounds to check the candidate fit. For classification, a tangent plane provides the corresponding check. The `gap` field is a numerical estimate of the remaining possible improvement in the fitting objective. The test suite compares the regression result with a direct full-grid linear program on small datasets.

Each fold stores its fitted layer under `stacking`, including the members, weights, intercepts, fitting loss, effective sample size and any exclusions. Use outer test scores for model comparisons. Once a winner has been selected on those scores, an independent validation sample is appropriate for assessing the selected procedure.

## Python and R

These examples require only the core installation. Both use the same three base methods and the concrete strength dataset. For a classification example use `iris`, target `Species` and task `classification`. Replace the two regression metrics in the output with `accuracy` and `log_loss`.

```python
from tabcompass import run_benchmark, tab_dataset

data = tab_dataset("uci_165")
result = run_benchmark(
    data, "Concrete compressive strength", "regression",
    models=["linear", "tree", "knn"], seed=42,
    tune="auto", stacking="auto",
)
layer = result["folds"][0]["stacking"]["stack_traditional"]
print(dict(zip(layer["members"], layer["weights"])))
print(result["scores"][["model", "status", "rmse", "pinball_loss"]])
```

```r
library(tabcompass)

data <- tab_dataset("uci_165")
result <- run_benchmark(
  data, "Concrete compressive strength", "regression",
  models = c("linear", "tree", "knn"), seed = 42L,
  tune = "auto", stacking = "auto"
)
layer <- result$folds[[1]]$stacking$stack_traditional
print(setNames(layer$weights, layer$members))
print(result$scores[c("model", "status", "rmse", "pinball_loss")])
```

To request all three scopes explicitly, prepare at least two traditional models and two foundation models first, then pass `stacking=["traditional", "foundation", "all"]` in Python or `stacking=c("traditional", "foundation", "all")` in R. Include the prepared model IDs in `models`. Point-only members have no individual quantile scores.
