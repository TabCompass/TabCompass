# 下载与许可 · Access and licences

TabCompass 1.0.0 · 2026-12-19 · 供已获授权的内部试用人员参考。本页记录当前目录及安装器的处理方式。实际授权以适用的法律、发布方协议及所选版本为准。

## 样本与评估 · Sample handling

- UCI 149 的官方 CSV 第 753 条记录有一列错位。仅在完整文件校验一致时，按 [UCI 原始压缩包](https://archive.ics.uci.edu/static/public/149/statlog+vehicle+silhouettes.zip) 的 xai.dat 首行在内存中还原 18 个特征和类别 bus。保留原文件与行号。
- In the verified UCI 149 CSV, record 753 is shifted by one column. The reader restores all 18 features and the bus class from the original xai.dat record before sampling. Cached bytes and row numbers are preserved.
- UCI 90 中的问号和 NaN 表示缺失。随机和重复分层留出时，只有一条记录的类别仅参与训练。测试指标不衡量这些类别的表现，完整多分类 ROC AUC 不可用。至少两个类别必须各有两条或更多记录。
- In UCI 90, both ? and NaN denote missing values. Random and repeated stratified holdouts keep single-row classes in training only. Test metrics do not assess those classes, and full multiclass ROC AUC is unavailable. At least two classes must have two or more records each.

## 初次使用

- **先试本机方法。** 完成基础安装后，鸢尾花、线性模型和决策树无需访问模型网站。R 和 Python 默认共用本机模型缓存。
- **先看需要什么。** 打开「资源库 → 模型库」并点击名称，查看任务、来源和许可。11 个版本可从发布方直接下载。其余 8 个版本只能导入已获准的本机文件。UQ 使用回归模型。
- **检查连接。** 在安装确认框或模型说明里点击「检查下载连接」。命令行可将下方的 tabicl 换为采用的模型 ID。检查由本机发起，不上传表格，不带模型账号凭据，不跟随跳转，不下载权重。打开程序或浏览目录不会触发此检查。
- **确认用途。** 软件、权重和输出的条款可能不同。特别是涉及企业研究、训练其他模型、堆叠或公开结果时，请先核对许可。所有入口遵循同一获取规则。
- **导入本机文件。** 点击「安装模型」，按发布方要求取得权限，再选择所列文件或文件夹。导入会检查文件、安装缺少的软件并试跑。SAP 会按需获取公开文本编码器。请勿共享账号或受限文件。

```sh
tabcompass info tabicl
tabcompass network tabicl
tabcompass network xgboost
tabcompass install tabicl --dry-run
```

第一和第四条只查看本机安装计划。中间两条联网检查。R 可运行 `tabcompass::check_model_network("tabicl")`，Python 可运行 `from tabcompass import check_model_network; check_model_network("tabicl")`。

### 是否需要 VPN

没有通用的 VPN 前置要求。取决于本机到所需官方站点的连接和账号资格。学校或单位可能有自己的网络政策。请使用获准的网络或向管理员申请访问。安装软件成功后，仍要单独检查权重来源。[pip 安装说明](https://pip.pypa.io/en/stable/cli/pip_install/) · [模型下载](https://huggingface.co/docs/huggingface_hub/en/guides/download) · [存储服务](https://huggingface.co/docs/hub/en/storage-backends) · [账号审批](https://huggingface.co/docs/hub/models-gated)

| 结果 | 含义和下一步 |
|---|---|
| 200 或其他 2xx | 本次请求得到响应。检查的是代表性文件或索引的响应头，不能确认大文件传输、依赖兼容、速度或磁盘空间。 |
| 3xx | 首站可达。文件可能转往 CDN 或 Xet 存储服务，仍需检查最终传输。 |
| 401、403 | 先核对本人账户、申请状态、使用条款或机构拦截策略。网络连接不会授予使用权。 |
| 407、429 | 分别检查代理认证或等待服务限流解除。 |
| TLS、超时、无法连接 | 检查系统时间、网络和证书，咨询管理员。不要关闭 HTTPS 验证。若配置代理，响应只能代表当前网络路径。 |
| 405、501 | 服务可能不支持 HEAD。可在浏览器打开官方页面核对。 |

### Getting started

The core examples work locally once installed. Go to **Library → Models**, expand a group, and select a model. Read the requirements and terms. **Check download access** or `tabcompass network MODEL` checks representative official endpoints using anonymous HTTPS HEAD requests. It sends no data table or model token, follows no redirects, and downloads no checkpoints. In the command block above, only the two network commands contact the publishers. R and Python share the local cache by default. The default setup covers both supported tasks. Shared files download once. UQ uses regression.

A VPN is not a general prerequisite. Test the network and account that will actually be used. A reachable package index gives no assurance about checkpoint transfers, CDN redirects, gated access or local dependencies. A proxy can change these results. Follow the institution’s network policy, keep certificate verification enabled, and request access from the publisher when necessary. Import approved files via **Local files**. Software or support files may still require internet access.

Only the eleven entries marked Publisher support automatic checkpoint downloads. For all other pretrained releases, choose **Set up model** and import the complete authorized file set. Web, CLI, R and Python follow the same policy. TabCompass checks the files, prepares missing software and verifies predictions offline. SAP also uses a public text encoder. Review the terms for your intended use, including stacking and publication.

## 堆叠与输出使用 · Stacking and reuse of outputs

手动导入只说明如何取得权重。自动堆叠使用折外预测训练组合模型，默认跳过 TabPFN 2.5、2.6、3、3.5、3.5 Fast（含对应微调版本）。这五个版本仅限符合资格的专业用户开展非商业、非生产研究或评估，禁止用输出训练、微调或蒸馏竞争模型。此默认设置不影响单独评估。指定模型组前，请确认每个成员允许将输出用于本次训练。少于两个合适成员时不自动堆叠。

Manual import describes how to obtain weights. Automatic stacking fits a model to out-of-fold predictions. It skips TabPFN 2.5, 2.6, 3, 3.5 and 3.5 Fast because their terms prohibit training competing models with outputs. This includes their fine-tunes. Individual evaluation remains available subject to the license. Check output rights for every member before explicitly selecting a group. Automatic groups need two eligible members.

- TabPFN v2 的内部测试与对外提供模型适用不同署名要求。使用其输出训练并对外提供的 AI 模型，名称须以 TabPFN 开头。See §10 of the v2 license for external sharing, including the TabPFN name prefix and the Built with PriorLabs-TabPFN notice where applicable.
- Causilo 1.5 可在许可范围内开展非商业研究并发表结果。它和上述非商业版 TabPFN 的商业、生产或对外托管服务（包括免费 API）需要另行许可。Causilo permits scholarly communication of compliant results. Commercial use, production and hosted services including free APIs require separate permission for Causilo and the non-commercial TabPFN versions.
- TabForestPFN 仅支持分类。使用作者发布的 tabforestpfn.pt 和实验性 Pre-LN 适配器，旧版同名文件不兼容。The pinned Hugging Face checkpoint contains trained final normalization parameters absent from the older GitHub implementation. The local pre-norm adapter loads all tensors strictly. Equivalence to the author's training implementation is unconfirmed.

### 辅助代码 · Additional runtime code

SAINT 按需获取[作者实现](https://github.com/somepago/saint/tree/e288e84c77a54cfd2ffb55a53678fb7cbbb16630/models)，见[该版本许可](https://github.com/somepago/saint/blob/e288e84c77a54cfd2ffb55a53678fb7cbbb16630/LICENSE)。Mitra 回归使用[补丁及版本声明](https://huggingface.co/autogluon/mitra-finetune/blob/b4701e8148dc33b00ed15d7086ff59816957cde4/README.md)。SAINT and Mitra regression fetch their pinned helper code on demand. TabForestPFN now uses the local adapter and no longer fetches third-party Python files.

## 模型目录 · Model directory

表内 ID 可用于 `tabcompass info MODEL`。文件数按两个任务合计并去重，包括配置文件，不含软件依赖。C 表示分类，R 表示回归。每个发布方链接对应所列任务。目录保留版本号，正式试验请另存安装计划中的精确修订号。

Use the ID with `tabcompass info MODEL`. The file count includes configuration files, excludes software and deduplicates shared files. C means classification, R regression. Save the exact revision in the plan for reproducibility.

- **发布方下载 / Publisher**　经用户选择后由本机直接获取。转交前检查原始许可、署名、修改记录和声明。[BSD 3-Clause](https://opensource.org/license/bsd-3-clause) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) · [OpenMDW 1.1](https://openmdw.ai/license/1-1/)
- **文件导入 / Local import**　TabPFN 各版本和 Causilo 需本人核对资格、用途及输出限制，自行取得文件。Obtain authorized files yourself after checking version-specific user and output restrictions.
- **本人申请 / Approval** 或 **手动导入 / Import**　需申请、授权链不完整或当前采取保守策略。Use only files you have permission to obtain and use. The launcher never supplies model weights.

### 预训练模型 · Pretrained models

| 模型 / ID | 任务与来源 / Source | 文件 / Files | 获取 / Access | 权重条款 / Terms |
|---|---|---|---|---|
| FirePFN (v0.0.4) · `firepfn` | [C](https://huggingface.co/LUHAI/FirePFN) | 1 | 发布方 / Publisher | [BSD-3-Clause + OpenMDW-1.1](https://huggingface.co/LUHAI/FirePFN/blob/c8316693a5d194eed061b16795769a60e4581ee7/LICENSE.md) |
| Kumo Tabular Small · `kumo` | [CR](https://huggingface.co/nvidia/Kumo-Tabular) | 2 分开 / separate | 发布方 / Publisher | [OpenMDW-1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/c5893d418e162b9f841ae179dc767afefff73831/LICENSE) |
| Kumo Tabular Large · `kumo_large` | [CR](https://huggingface.co/nvidia/Kumo-Tabular) | 2 分开 / separate | 发布方 / Publisher | [OpenMDW-1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/c5893d418e162b9f841ae179dc767afefff73831/LICENSE) |
| Kumo Tabular Medium · `kumo_medium` | [CR](https://huggingface.co/nvidia/Kumo-Tabular) | 2 分开 / separate | 发布方 / Publisher | [OpenMDW-1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/c5893d418e162b9f841ae179dc767afefff73831/LICENSE) |
| LightPFN-2 (v2.0.1) · `lightpfn_2` | [CR](https://huggingface.co/ueuegio/LightPFN) | 4 分开 / separate | 发布方 / Publisher | [Apache-2.0](https://huggingface.co/ueuegio/LightPFN/blob/9bada8372358f06ff6db9a4e283f59c6928929ba/LICENSE) |
| Mitra v2 · `mitra_v2` | [C](https://huggingface.co/autogluon/mitra-classifier-2) · [R](https://huggingface.co/autogluon/mitra-regressor-2) | 4 分开 / separate | 发布方 / Publisher | [Apache-2.0](https://huggingface.co/autogluon/mitra-classifier-2) |
| TabDPT v1.3 · `tabdpt` | [CR](https://huggingface.co/Layer6/TabDPT) | 1 共用 / shared | 发布方 / Publisher | [Apache-2.0](https://huggingface.co/Layer6/TabDPT/blob/a5ca6e01c0fa09ec68c73e958e5199d1932abb3a/LICENSE) |
| TabICL v2 · `tabicl` | [CR](https://huggingface.co/jingang/TabICL) | 2 分开 / separate | 发布方 / Publisher | [BSD-3-Clause](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/README.md) |
| TabPFNMix 1.0 · `tabpfnmix_1_0` | [C](https://huggingface.co/autogluon/tabpfn-mix-1.0-classifier) · [R](https://huggingface.co/autogluon/tabpfn-mix-1.0-regressor) | 4 分开 / separate | 发布方 / Publisher | [Apache-2.0](https://huggingface.co/autogluon/tabpfn-mix-1.0-classifier) |
| TabSil 1.5 · `tabsil_1_5` | [CR](https://huggingface.co/aiden-jeon/tabsil-1-5) | 2 共用 / shared | 发布方 / Publisher | [Apache-2.0](https://huggingface.co/aiden-jeon/tabsil-1-5#license) |
| TabPFN v2 · `tabpfn_v2` | [C](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) · [R](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) | 2 分开 / separate | 手动导入 / Import | [Prior Labs 1.1](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/275f19d2add9c2c0de38f9ebaded3856599fa2e7/LICENSE.txt) |
| Causilo 1.5 · `causilo_1_5` | [CR](https://huggingface.co/nums-ai/causilo-1.5) | 4 分开 / separate | 手动导入 / Import | [Causilo · Non-Commercial](https://huggingface.co/nums-ai/causilo-1.5/blob/669e341ffaaa1c0d2373aa952dd514ecce23516f/LICENSE) |
| TabPFN 2.5 · `tabpfn_2_5` | [CR](https://huggingface.co/Prior-Labs/tabpfn_2_5) | 2 分开 / separate | 手动导入 / Import | [Prior Labs · Non-Commercial](https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/6c45f3a6d0d07c6c5f62572e04a0c2929de91b8b/LICENSE) |
| TabPFN 2.6 · `tabpfn_2_6` | [CR](https://huggingface.co/Prior-Labs/tabpfn_2_6) | 2 分开 / separate | 手动导入 / Import | [Prior Labs · Non-Commercial](https://huggingface.co/Prior-Labs/tabpfn_2_6/blob/24148873a9a5992b429833d07363690dcffd02a8/LICENSE) |
| TabPFN 3 · `tabpfn_3` | [CR](https://huggingface.co/Prior-Labs/tabpfn_3) | 2 分开 / separate | 手动导入 / Import | [Prior Labs · Non-Commercial](https://huggingface.co/Prior-Labs/tabpfn_3/blob/24a16a89d245878b846555110985634aa2e656d7/LICENSE) |
| TabPFN 3.5 · `tabpfn_3_5` | [CR](https://huggingface.co/Prior-Labs/tabpfn_3_5) | 1 共用 / shared | 手动导入 / Import | [Prior Labs · Non-Commercial](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/LICENSE) |
| TabPFN 3.5 Fast · `tabpfn_3_5_fast` | [CR](https://huggingface.co/Prior-Labs/tabpfn_3_5) | 1 共用 / shared | 手动导入 / Import | [Prior Labs · Non-Commercial](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/LICENSE) |
| SAP-RPT-1-OSS / ConTextTab · `sap_rpt_1_oss` | [CR](https://huggingface.co/SAP/sap-rpt-1-oss) | 1 共用 / shared | 本人申请 / Approval | [Apache-2.0 · gated](https://huggingface.co/SAP/sap-rpt-1-oss) |
| TabForestPFN · `tabforestpfn` | [C](https://huggingface.co/FelixdenBreejen/TabForestPFN/tree/9c7138857460a25f86d20034cb034a7abf4230ac) | 1 | 发布方 / Publisher | [MIT](https://huggingface.co/FelixdenBreejen/TabForestPFN/blob/9c7138857460a25f86d20034cb034a7abf4230ac/README.md) |

### 在本机训练 · Local fitting

下列方法不需要预训练权重。依赖由本机安装。链接指向相关项目或实现，实际安装包和依赖可能另有条款。No checkpoint is required. Linked projects and local implementations may have different terms. Check each installed dependency before redistribution.

| 方法 / ID | 任务与项目 / Project | 准备 / Setup | 参考条款 / Reference |
|---|---|---|---|
| Gradient boosting · `boosting` | [CR](https://scikit-learn.org/) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| CatBoost · `catboost` | [CR](https://github.com/catboost/catboost) | 另装依赖 / Optional | [软件 / Software](https://github.com/catboost/catboost/blob/master/LICENSE) |
| EBM (InterpretML) · `ebm` | [CR](https://github.com/interpretml/interpret) | 另装依赖 / Optional | [软件 / Software](https://github.com/interpretml/interpret/blob/develop/LICENSE) |
| Elastic Net · `elastic_net` | [R](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| Extra Trees · `extra_trees` | [CR](https://scikit-learn.org/) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| FT-Transformer / RTDL · `ft_transformer` | [CR](https://github.com/yandex-research/rtdl-revisiting-models) | 另装依赖 / Optional | [pytabkit](https://github.com/dholzmueller/pytabkit/blob/main/LICENSE.txt) |
| Gaussian kernel (UQ) · `kernel` | R | 基础安装 / Core | TabCompass · UQ |
| Kernel SVM (RBF) · `kernel_svm` | [CR](https://scikit-learn.org/stable/modules/svm.html) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| K-Nearest Neighbors (KNN) · `knn` | [CR](https://scikit-learn.org/stable/modules/neighbors.html) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| Lasso · `lasso` | [R](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| LightGBM · `lightgbm` | [CR](https://github.com/microsoft/LightGBM) | 另装依赖 / Optional | [软件 / Software](https://github.com/microsoft/LightGBM/blob/master/LICENSE) |
| Logistic / Linear regression · `linear` | [CR](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| Ridge regression · `logistic_ridge` | [CR](https://scikit-learn.org/) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| Tabular ResNet · `mlp` | [CR](https://pytorch.org/) | 另装依赖 / Optional | [软件 / Software](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| NGBoost · `ngboost` | [CR](https://github.com/stanfordmlgroup/ngboost) | 另装依赖 / Optional | [软件 / Software](https://github.com/stanfordmlgroup/ngboost/blob/master/LICENSE) |
| NODE · `node` | [CR](https://github.com/Qwicen/node) | 另装依赖 / Optional | [pytorch-tabular](https://github.com/manujosephv/pytorch_tabular/blob/main/LICENSE) |
| Random Forest · `random_forest` | [CR](https://scikit-learn.org/) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| RealMLP / PyTabKit · `realmlp` | [CR](https://github.com/dholzmueller/pytabkit) | 另装依赖 / Optional | [软件 / Software](https://github.com/dholzmueller/pytabkit/blob/main/LICENSE.txt) |
| RTDL ResNet · `rtdl_resnet` | [CR](https://github.com/yandex-research/rtdl-revisiting-models) | 另装依赖 / Optional | [pytabkit](https://github.com/dholzmueller/pytabkit/blob/main/LICENSE.txt) |
| SAINT · `saint` | [CR](https://github.com/somepago/saint) | 另装依赖 / Optional | [软件 / Software](https://github.com/somepago/saint/blob/e288e84c77a54cfd2ffb55a53678fb7cbbb16630/LICENSE) |
| MLP (scikit-learn) · `sklearn_mlp` | [CR](https://scikit-learn.org/) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| TabM · `tabm` | [CR](https://github.com/yandex-research/tabm) | 另装依赖 / Optional | [软件 / Software](https://github.com/yandex-research/tabm/blob/main/LICENSE) |
| TabNet / DreamQuark · `tabnet` | [CR](https://github.com/dreamquark-ai/tabnet) | 另装依赖 / Optional | [软件 / Software](https://github.com/dreamquark-ai/tabnet/blob/develop/LICENSE) |
| TabR · `tabr` | [CR](https://github.com/yandex-research/tabular-dl-tabr) | 另装依赖 / Optional | [pytabkit](https://github.com/dholzmueller/pytabkit/blob/main/LICENSE.txt) |
| Decision Tree · `tree` | [CR](https://scikit-learn.org/stable/modules/tree.html) | 基础安装 / Core | [软件 / Software](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| XGBoost · `xgboost` | [CR](https://github.com/dmlc/xgboost) | 另装依赖 / Optional | [软件 / Software](https://github.com/dmlc/xgboost/blob/master/LICENSE) |

## 数据目录 · Dataset directory

**随包提供 / Included**　十份 CSV 的作者、版本变更和许可见 [署名清单](ATTRIBUTION.md)。九份采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，保留作者、来源、许可、修改说明及适用声明。企鹅示例标为 [CC0](https://creativecommons.org/publicdomain/zero/1.0/)，仍保留学术出处。See the file-level notices for all ten snapshots. Retain applicable attribution and mark changes.

**科研引用 / Citations**　UCI 15、174、189、560、697 及 Palmer Penguins 的引用或致谢指引见数据详情和 [署名清单](ATTRIBUTION.md)。See dataset details and the linked notes for the publication requests.

**按需下载 / On demand**　另外 63 份 UCI 数据均为 CC BY 4.0。点击「下载并使用」后从官方来源下载，并对照已核验文件检查 SHA-256。R 与 Python 使用同一存储位置时共用副本。「删除」仅移除该副本。超过 10 万行时，网页默认随机抽取 10,000 行，种子为 42，可调整或取消。

Choose **Download & use** for the 63 reviewed UCI releases. TabCompass verifies the publisher’s file by SHA-256. R and Python share one copy at the same storage location. **Delete** removes that copy only. For tables above 100,000 rows the UI initially samples 10,000 rows with seed 42. API calls read the full table unless sampling is requested.

In R or Python, call `download_dataset("uci_1")`, then `tab_dataset("uci_1")`. To remove the verified download call `remove_dataset("uci_1")`. Only the 10 included examples ship with TabCompass. A new release needs its own license and file review before automatic fetching is enabled. See the publisher links below for attribution and terms.

The cached file is unchanged. When reading archives, the program labels the columns of Yacht and Poker Hand, joins the two Poker Hand files in training/test order, combines SML2010 parts in order and converts dates to ISO format, distinguishes five lags in Residential Building and reads only train.csv for Superconductivity. This does not enforce the publisher’s original train/test split. Review exclusions, splitting and sampling before publishing.

缓存保留原文件。读取时为游艇和扑克牌数据补充列名，按训练、测试顺序合并扑克牌文件，按原顺序合并 SML2010 并统一日期格式，给住宅建筑数据的五组滞后变量分别命名，超导数据只读 train.csv。评估按当前设置重新划分，不会强制保留来源的训练测试划分。

| 条目 / ID | 来源 / Source | 方式 / Access | 许可提示 / Terms |
|---|---|---|---|
| `digits` | [Handwritten digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `iris` | [Iris species](https://archive.ics.uci.edu/dataset/53/iris) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `palmer_penguins` | [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) | 随包 / Included | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `uci_144` | [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_165` | [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_17` | [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_291` | [Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_560` | [Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_9` | [Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `wine` | [Wine cultivars](https://archive.ics.uci.edu/dataset/109/wine) | 随包 / Included | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_1` | [Abalone](https://archive.ics.uci.edu/dataset/1/abalone) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_101` | [Tic-Tac-Toe Endgame](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_110` | [Yeast](https://archive.ics.uci.edu/dataset/110/yeast) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_12` | [Balance Scale](https://archive.ics.uci.edu/dataset/12/balance+scale) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_146` | [Statlog (Landsat Satellite)](https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_149` | [Statlog (Vehicle Silhouettes)](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_15` | [Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_151` | [Connectionist Bench (Sonar, Mines vs. Rocks)](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_158` | [Poker Hand](https://archive.ics.uci.edu/dataset/158/poker+hand) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_159` | [MAGIC Gamma Telescope](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_162` | [Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_174` | [Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_182` | [Concrete Slump Test](https://archive.ics.uci.edu/dataset/182/concrete+slump+test) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_183` | [Communities and Crime](https://archive.ics.uci.edu/dataset/183/communities+and+crime) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_186` | [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_189` | [Parkinsons Telemonitoring](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_19` | [Car Evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_2` | [Adult](https://archive.ics.uci.edu/dataset/2/adult) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_22` | [Chess (King-Rook vs. King-Pawn)](https://archive.ics.uci.edu/dataset/22/chess+king+rook+vs+king+pawn) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_222` | [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_235` | [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_242` | [Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_243` | [Yacht Hydrodynamics](https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_265` | [Physicochemical Properties of Protein Tertiary Structure](https://archive.ics.uci.edu/dataset/265/physicochemical+properties+of+protein+tertiary+structure) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_274` | [SML2010](https://archive.ics.uci.edu/dataset/274/sml2010) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_275` | [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_29` | [Computer Hardware](https://archive.ics.uci.edu/dataset/29/computer+hardware) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_294` | [Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_31` | [Covertype](https://archive.ics.uci.edu/dataset/31/covertype) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_320` | [Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_33` | [Dermatology](https://archive.ics.uci.edu/dataset/33/dermatology) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_336` | [Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_350` | [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_365` | [Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_374` | [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_39` | [Ecoli](https://archive.ics.uci.edu/dataset/39/ecoli) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_42` | [Glass Identification](https://archive.ics.uci.edu/dataset/42/glass+identification) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_43` | [Haberman's Survival](https://archive.ics.uci.edu/dataset/43/haberman+s+survival) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_437` | [Residential Building](https://archive.ics.uci.edu/dataset/437/residential+building+data+set) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_440` | [SGEMM GPU kernel performance](https://archive.ics.uci.edu/dataset/440/sgemm+gpu+kernel+performance) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_45` | [Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_46` | [Hepatitis](https://archive.ics.uci.edu/dataset/46/hepatitis) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_464` | [Superconductivty Data](https://archive.ics.uci.edu/dataset/464/superconductivty+data) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_47` | [Horse Colic](https://archive.ics.uci.edu/dataset/47/horse+colic) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_477` | [Real Estate Valuation](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_492` | [Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_52` | [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_545` | [Rice (Cammeo and Osmancik)](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_571` | [HCV data](https://archive.ics.uci.edu/dataset/571/hcv+data) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_59` | [Letter Recognition](https://archive.ics.uci.edu/dataset/59/letter+recognition) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_597` | [Productivity Prediction of Garment Employees](https://archive.ics.uci.edu/dataset/597/productivity+prediction+of+garment+employees) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_602` | [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_63` | [Lymphography](https://archive.ics.uci.edu/dataset/63/lymphography) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_697` | [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_73` | [Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_76` | [Nursery](https://archive.ics.uci.edu/dataset/76/nursery) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_78` | [Page Blocks Classification](https://archive.ics.uci.edu/dataset/78/page+blocks+classification) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_80` | [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_81` | [Pen-Based Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_850` | [Raisin](https://archive.ics.uci.edu/dataset/850/raisin) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_87` | [Servo](https://archive.ics.uci.edu/dataset/87/servo) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_90` | [Soybean (Large)](https://archive.ics.uci.edu/dataset/90/soybean+large) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| `uci_94` | [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) | 外部 / External | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |

原始 TabCompass 代码仅限已获授权的内部试用。第三方材料保留各自的权利。This internal evaluation build is not licensed for public distribution. Third-party materials retain their own terms. See [authorizations](authorizations.md).
