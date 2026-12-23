# TabBench 1.0.0 · 本机环境与模型安装 / Local runtimes and model setup

## 在本机使用模型

R 和 Python 界面使用同一个本地 Python 引擎。推荐使用常规 64 位 CPython 3.12。基础安装支持 Python 3.10 至 3.13。可选模型还有各自的版本和平台要求。

1. 打开「资源库 → 模型库」，默认显示「全部模型」。初次使用可从「本次可用」选择线性模型、决策树或 K 近邻。运行这些方法无需下载预训练权重。
2. 在「需要准备」中查找模型。点击「安装模型」，确认需要的任务。支持自动下载时，默认选中所有可用任务，可取消其中一项。共用权重只下载一次，所需依赖另计。安装完成后可直接加入评估或预测。选择模型名称可查看来源、使用条款和安装要求。
3. 看到「本机导入」或「需授权」时，点击「安装模型」查看所需文件，从发布方获取获准文件，再选择列出的文件或整个文件夹。导入后将安装所需软件并验证预测。首次使用可能联网获取公开辅助文件。
4. 自训模型使用「上传自己的模型」。选择 ONNX 格式后，首次使用需先安装并验证 ONNX 环境，再选择包含权重的单个文件。TabDPT 和 NPZ 有独立的导入入口。

## Using a model locally

The R and Python interfaces share a local Python engine. Standard 64-bit CPython 3.12 is recommended. The core package supports Python 3.10 through 3.13. Optional models have additional requirements.

1. Open **Library → Models**. Linear models, decision trees and nearest neighbors in **Ready now** work without pretrained weights.
2. Find an optional model under **Setup needed**. Choose **Set up model** and confirm the tasks. Automatic setup selects both supported tasks by default. You can uncheck either. Shared files are fetched once and the size excludes dependencies. Once ready, add the model to evaluation or prediction. Select its name to review the source, terms and requirements.
3. For **Local import** or **Access required**, choose **Set up model** to see the required files. Obtain the authorized files from the publisher and select the listed files or folder. TabBench installs the required dependencies and tests predictions. First use may fetch public support files.
4. For a trained model, choose **Import your model**. Set up ONNX Runtime before selecting a single ONNX file with embedded weights. TabDPT and NPZ have separate import options.

## 验证范围 / Scope of verification

**旧版独立安装参考**　新版可通过「模型库 → 管理与删除本机模型」查看本机实际占用。兼容的新安装共享数值库和 PyTorch，专用依赖保留在独立目录中。

Windows 11 x86_64、CPython 3.12.14。基础环境中未安装下表三项。每项在独立环境中安装后均通过本机 CPU 测试。下表体积包含各自的依赖，不含下载缓存。实际占用随平台和依赖版本变化。

**Earlier standalone measurements**. Check Models → Manage local models for current usage. Compatible new installs share numerical libraries and PyTorch while retaining private model-specific packages.

Tested on Windows 11 x86_64 with CPython 3.12.14. Each runtime below was installed into a separate environment from a core installation without these packages. Sizes include each runtime’s dependencies and exclude download caches. Actual sizes vary.

| 本机运行环境 / Local runtime | 验证内容 / Verification | 本次占用 / Observed size |
| --- | --- | ---: |
| [XGBoost CPU 3.4.1](https://pypi.org/project/xgboost-cpu/3.4.1/#files) | Iris 分类、UCI 291 回归和自动调参 / Classification, regression and automatic tuning | 324 MiB |
| [CatBoost 1.2.10](https://pypi.org/project/catboost/1.2.10/#files) | Iris 分类、UCI 291 回归和自动调参 / Classification, regression and automatic tuning | 782 MiB |
| [ONNX 1.23.2](https://pypi.org/project/onnx/1.23.2/#files) + [ONNX Runtime 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/#files) | 导入、拒绝损坏文件和恒等映射预测 / Import, invalid-file rejection and identity prediction | 398 MiB |

**混合设备实测**　在 Windows 11 x86_64 的 NVIDIA GeForce RTX 4080 SUPER 上，使用已安装的 PyTorch 2.8.0 和 CUDA 12.8 运行 TabICLv2 和 TabDPT 1.3。用鸢尾花分类和混凝土抗压强度回归子集分别验证两种基础模型、两种 CPU 传统方法及三个堆叠。该测试复用了本地环境和权重，未测试全新 CUDA 安装。

**Mixed devices** on Windows 11 x86_64 with an NVIDIA GeForce RTX 4080 SUPER, PyTorch 2.8.0 and CUDA 12.8. Both Iris classification and a concrete-strength regression subset completed with TabICLv2 and TabDPT 1.3 on CUDA, two classical methods on CPU and three fitted stacks. The test reused an existing GPU runtime and local weights. A fresh CUDA installation remains untested.

**兼容性推定**　以下要求来自本版本的安装策略、上游文档和发行文件标签。macOS、Linux 和 Windows ARM64 未在本次测试中实机验证。表中版本是各模型新安装时的条件之一，实际可用性还取决于其他依赖、设备和驱动。模型库中的本机状态优先。

**Expected compatibility** below is based on the installer, upstream documentation and published wheel tags. macOS, Linux and Windows ARM64 were outside this hardware test. Other dependencies, devices and drivers can impose additional requirements. Check **Local status** in the model library.

在 Windows 上使用 pip 的目标平台参数和 CPython 3.12 标签做依赖解析。macOS 14（arm64、x86_64）与 glibc 2.39 Linux（aarch64、x86_64）均可解析本版核心包、XGBoost 3.4.1 和 CatBoost 1.2.10 的二进制依赖。目标平台仍需实机验证原生库、系统权限和导入结果。

Using CPython 3.12 target tags, pip resolved wheels for the core package, XGBoost 3.4.1 and CatBoost 1.2.10 on macOS 14 (arm64 and x86_64) and glibc 2.39 Linux (aarch64 and x86_64). This was a cross-platform dry run on Windows. Native library loading, permissions and predictions still require testing on those systems.

| 方法 / Method | Windows x86_64 | macOS Intel | macOS Apple Silicon | Linux x86_64 / aarch64 |
| --- | --- | --- | --- | --- |
| [XGBoost](https://xgboost.readthedocs.io/en/stable/install.html) | CPU | CPU · 10.15+ | CPU · 12+ | CPU · glibc 2.17+ |
| [CatBoost](https://catboost.ai/docs/en/installation/python-installation-method-pip-install) | CPU | CPU · 11+ | CPU · 12+¹ | CPU · glibc 2.17+ |
| [ONNX Runtime](https://onnxruntime.ai/docs/install/) | CPU | CPU · 13+ | CPU · 13+ | CPU · glibc 2.27+ |
| [LightGBM](https://pypi.org/project/lightgbm/4.7.0/#files) | CPU | CPU · 10.15+ | CPU · 12+ | CPU · glibc 2.27+ / 2.17+ |
| [PyTorch 2.8](https://pypi.org/project/torch/2.8.0/#files) · Tabular ResNet / TabM / TabICL | CPU / CUDA | — | CPU · 12+¹, MPS³ | glibc 2.28+ · CPU / CUDA² |
| [Kumo](https://pypi.org/project/structured-data-models/0.3.0/) | CPU / CUDA | — | CPU · 12+¹ | glibc 2.28+ · CPU / CUDA² |
| [TabPFN](https://pypi.org/project/tabpfn/10.3.0/) | CPU / CUDA | — | CPU, MPS³ · 14+ | glibc 2.28+ · CPU / CUDA² |
| [TabDPT 1.3.2](https://pypi.org/project/tabdpt/1.3.2/) | CPU / CUDA | — | CPU · [14+](https://pypi.org/project/faiss-cpu/1.12.0/#files) | glibc 2.28+ · CPU / CUDA² |
| [FirePFN](https://pypi.org/project/firepfn/0.0.4/) | — | — | — | CUDA² · Python 3.12–3.13 |
| TabFlex | CUDA | — | — | CUDA² |

¹ 含 [scikit-learn](https://pypi.org/project/scikit-learn/1.7.2/#files) 等引擎依赖的要求。Includes engine requirements such as scikit-learn.

² 此版本自动配置 CUDA 仅面向 Windows 和 Linux x86_64 的兼容 NVIDIA 显卡。Mac 不使用 CUDA。本版 XGBoost、CatBoost、LightGBM 和 ONNX 适配器均使用 CPU。Automatic CUDA setup targets compatible NVIDIA GPUs on Windows and Linux x86_64. Macs do not use CUDA. The XGBoost, CatBoost, LightGBM and ONNX adapters use CPU on every platform. See the [PyTorch CPU](https://download.pytorch.org/whl/cpu/torch/) and [CUDA 12.8](https://download.pytorch.org/whl/cu128/torch/) indexes.

³ Apple 芯片 Mac 请使用原生 arm64 Python。CPU 与 Apple GPU 共用安装文件。「自动检测」会先检查本机 [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html)。部分算子可能无法在 GPU 上运行。TabPFN 还要逐任务通过样例验证，新装环境在 macOS 14 及以上优先使用 PyTorch 2.13。手动指定 GPU 时如遇错误，请改用 CPU。自动模式遇到可识别的 GPU 异常时，在剩余时限内尝试 CPU 一次。旧版已就绪的 CPU 环境可以继续使用。仅支持 CUDA 的模型无法改用 Apple GPU。

Use native arm64 Python on Apple silicon. CPU and Apple GPU share one installation. The [Metal backend](https://developer.apple.com/metal/pytorch/) is opt-in or detected after a successful PyTorch check. For TabPFN, each task needs a separate model check. A new setup on macOS 14+ selects PyTorch 2.13. Existing CPU setups remain usable. Unsupported operators may fail. Auto retries recognized GPU errors once on CPU within the remaining budget. When using an explicit accelerator, select CPU manually after failure. CUDA-only models cannot use Metal.

**下载检查 / Access check**　使用「检查下载连接」或 `tabbench network tabicl` 可检查软件与权重的官方来源。响应头和重定向不能证明完整文件传输成功。The check makes anonymous requests for headers only. It does not grant access or guarantee a full download.

“—” 表示当前安装器没有匹配的自动安装方案。An em dash indicates that this release has no matching automatic installer.

## 版本选择与故障排除 / Versions and troubleshooting

**自动准备依赖**　选择模型后才会安装。Apple 芯片上，TabICL 分类可使用 MPS，回归和区间推断始终使用 CPU。XGBoost 会自动在独立进程中复用 scikit-learn 提供的 OpenMP。Linux 上，FirePFN 先检查 C 编译器和 Python 头文件。缺少工具时，受支持的 x86-64 Ubuntu/Debian 环境会从已配置的 APT 软件源下载并解压到该模型的私有目录，无需管理员权限。仍需可用的系统软件源索引和 NVIDIA 驱动。

**Automatic dependency setup**　Setup runs when you choose the model. On Apple Silicon, TabICL classification can use MPS. Regression and interval estimation use CPU. XGBoost automatically reuses scikit-learn’s OpenMP in a child process. For FirePFN on Linux, TabBench checks the compiler and Python headers first. On supported x86-64 Ubuntu/Debian systems, missing tools are fetched from configured APT repositories and unpacked inside the model environment without administrator access. Working package indexes and an NVIDIA driver are required.

**Mac 与 XGBoost**　展开「本机环境」查看 Python 的架构。Apple Silicon 建议使用原生 arm64 Python。若报告缺少 `libomp.dylib`，可在与 Python 架构一致的 Homebrew 环境运行 `brew install libomp` 后重试。TabBench 不会自动安装系统库。参见 [Homebrew](https://formulae.brew.sh/formula/libomp) 和 [XGBoost 的 OpenMP 配置](https://github.com/dmlc/xgboost/blob/master/cmake/FindOpenMPMacOS.cmake)。

**XGBoost on Mac**　Check the Python architecture under **This computer**. Prefer native arm64 Python on Apple Silicon. If `libomp.dylib` is missing, use Homebrew for that architecture, run `brew install libomp`, then retry. TabBench leaves system libraries to the user. See [Homebrew](https://formulae.brew.sh/formula/libomp) and [XGBoost’s OpenMP configuration](https://github.com/dmlc/xgboost/blob/master/cmake/FindOpenMPMacOS.cmake).

**Windows**　缺少 DLL 时，检查与 Python 架构相符的 [Microsoft Visual C++ 运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)。Windows ARM64 的预编译依赖较少，当前安装器不提供原生 CatBoost、LightGBM 或固定 PyTorch 2.11 的 TabSiL。For a missing DLL, check the Visual C++ Redistributable for your Python architecture. Native Windows ARM64 has fewer available wheels. This installer excludes CatBoost, LightGBM and TabSiL (pinned Torch 2.11) there.

**XGBoost 版本 / Versions**　macOS 使用 [3.4.1](https://pypi.org/project/xgboost/3.4.1/#files)（Python 3.12–3.13）或 [3.2.0](https://pypi.org/project/xgboost/3.2.0/#files)（Python 3.10–3.11）。Windows 和 Linux 使用相应的 [CPU 版本](https://pypi.org/project/xgboost-cpu/3.2.0/#files)，glibc 2.17–2.27 的 Linux 使用 [2.1.4](https://pypi.org/project/xgboost-cpu/2.1.4/#files)。macOS uses XGBoost 3.4.1 with Python 3.12–3.13 and 3.2.0 with Python 3.10–3.11. Windows and Linux use CPU wheels. Linux with glibc 2.17–2.27 uses the older 2.1.4 CPU wheel.

**ONNX**　Intel Mac、macOS 13、Python 3.10 或 Linux glibc 2.27 使用 [ONNX Runtime 1.23.2](https://pypi.org/project/onnxruntime/1.23.2/#files)。模型的算子版本须与运行环境兼容。Intel Macs, macOS 13, Python 3.10 and Linux with glibc 2.27 use ONNX Runtime 1.23.2. Export an operator set supported by that runtime.

**其他模型 / Other models**　[Kumo](https://pypi.org/project/structured-data-models/0.3.0/) 和 [TabSiL](https://pypi.org/project/tabsil/0.2.6/) 需要 Python 3.11 及以上。[Causilo](https://pypi.org/project/causilo/1.5.1/) 的 [PyTorch 2.13](https://pypi.org/project/torch/2.13.0/#files) 在 Apple Silicon 上需要 macOS 14 及以上。其他神经网络与基础模型会使用各自的 PyTorch 依赖。Kumo and TabSiL require Python 3.11 or later. Causilo uses PyTorch 2.13, which requires macOS 14 or later on Apple Silicon. Other neural and foundation models use their own PyTorch dependencies.

**离线使用 / Offline use**　首次准备前请确认网络、剩余空间和模型访问权限。已验证的本机环境可复用。可在启动前设置 `TABBENCHR_CACHE_DIR` 指定缓存目录。Check network access, free space and model permissions before first use. Verified local environments are reusable. Set `TABBENCHR_CACHE_DIR` before launch to choose a cache location.

## 安装和兼容性 / Installation and compatibility

R 与 Python 使用相同的存储目录时，优先复用兼容的工作台环境。新装的 TabICL、TabDPT、Kumo 和 TabM 各自拥有独立的依赖目录。相同后端的不同权重（如 TabPFN 各版本）可以复用同一环境。兼容的数值库和 PyTorch 按 Python、操作系统和设备共享，模型专属版本优先。旧环境和权重继续按原位置读取。更新主程序不触发模型下载。

When storage is shared, R and Python look for a compatible workbench engine first. New TabICL, TabDPT, Kumo and TabM installations have separate writable environments. Checkpoints using the same backend, including TabPFN variants, may share one environment. Compatible numerical libraries and PyTorch are shared by interpreter ABI, platform and device. Private packages take precedence. Existing environments and weights stay in place. Application updates do not download models.
