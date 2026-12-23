"""Offline capability checks and opt-in, isolated CPU estimators.

Wheel tags rule out unsupported installers. A successful local fit and
prediction, including native dependencies, determines estimator readiness.
"""
from functools import lru_cache
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
from threading import Lock
from time import monotonic

from ._model_lock import using_models
from ._process import run_probe
from ._runtime import cache_root, setup_lock

TREE_MODELS = frozenset(("xgboost", "catboost"))
OPTIONAL_CPU_MODELS = TREE_MODELS | {"custom_fm"}
TORCH_MODELS = frozenset(("mlp", "tabm", "tabicl", "tabdpt", "custom_tabdpt", "kumo"))
_CHECK_LOCK = Lock()


def _version(value):
    return tuple(int(digit) for digit in re.findall(r"\d+", value)[:2])


@lru_cache(maxsize=1)
def host_info():
    """Identify the Python process that will load a wheel, including Rosetta."""
    system = platform.system()
    arch = platform.machine().lower()
    release = platform.release()
    translated = False
    glibc = ""
    if system == "Windows":
        # machine() may report the physical host instead of emulated Python.
        arch = sysconfig.get_platform().lower().removeprefix("win-")
        release = platform.win32_ver()[0] or release
    elif system == "Darwin":
        release = platform.mac_ver()[0]
        if arch == "x86_64":
            try:
                probe = subprocess.run(["/usr/sbin/sysctl", "-in", "sysctl.proc_translated"],
                                       capture_output=True, timeout=2, text=True)
                translated = probe.stdout.strip() == "1"
            except (OSError, subprocess.TimeoutExpired):
                pass
    elif system == "Linux":
        name, number = platform.libc_ver()
        glibc = number if name == "glibc" else ""
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(arch, arch)
    return dict(system=system, os="macOS" if system == "Darwin" else system, release=release,
                arch=arch, translated=translated, glibc=glibc, python=platform.python_version(),
                implementation=platform.python_implementation(), bits=64 if sys.maxsize > 2**32 else 32,
                free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")))


def installer_requirement(model, device="cpu", *, torch=False, host=None):
    """Return the unmet requirement for a new install, not for a working backend."""
    host = host or host_info()
    os_name, arch = host["system"], host["arch"]
    python, release = _version(host["python"]), _version(host["release"])
    if (host["implementation"] != "CPython" or host["bits"] != 64 or host["free_threaded"] or
            not (3, 10) <= python <= (3, 13)):
        return "CPython 3.10–3.13 · 64-bit · GIL"
    if os_name not in ("Windows", "Linux", "Darwin") or arch not in ("x86_64", "arm64"):
        return "Windows / Linux / macOS · x86_64 / arm64"
    if model in ("kumo", "kumo_medium", "kumo_large", "tabsil_1_5") and python < (3, 11):
        return "Python 3.11–3.13"
    if model in TORCH_MODELS:
        torch = True
    if torch and device == "mps" and (os_name != "Darwin" or arch != "arm64" or host.get("translated")):
        return "macOS · Apple Silicon · arm64 Python · PyTorch MPS"
    if torch and device == "cuda" and (os_name == "Darwin" or arch != "x86_64"):
        return "Windows / Linux · x86_64 · NVIDIA CUDA"
    if os_name == "Windows" and arch == "arm64":
        # The pinned torch 2.11.0 index lacks a native Windows ARM wheel.
        if model in ("catboost", "lightgbm", "tabsil_1_5") or python < (3, 12):
            return "Windows x86_64"
    if os_name == "Darwin":
        if torch and arch == "x86_64":
            return "macOS · Apple Silicon · arm64 Python"
        minimum = (12, 0) if arch == "arm64" else (11, 0) if model == "catboost" else (10, 15)
        if model in ("tabdpt", "custom_tabdpt", "causilo_1_5") or (model.startswith("tabpfn_") and device == "mps"):
            minimum = (14, 0)
        if model in ("realmlp","rtdl_resnet","ft_transformer","tabr") and arch == "arm64":
            minimum = (14, 0)
        if model == "custom_fm":
            minimum = (13, 0)
        if release and release < minimum:
            return f"macOS ≥ {minimum[0]}.{minimum[1]}"
    if os_name == "Linux":
        needs_newer_glibc = model == "custom_fm" or (model == "lightgbm" and arch == "x86_64")
        minimum = (2, 28) if torch else (2, 27) if needs_newer_glibc else (2, 17)
        if _version(host["glibc"]) < minimum:
            return f"Linux · glibc ≥ {minimum[0]}.{minimum[1]}"
    return None


def _packages(model, host):
    if model == "custom_fm":
        legacy = (_version(host["python"]) < (3, 11)
                  or (host["system"] == "Darwin" and (host["arch"] == "x86_64"
                      or _version(host["release"]) < (14, 0)))
                  or (host["system"] == "Linux" and _version(host["glibc"]) < (2, 28)))
        return ["onnx==1.23.2", "onnxruntime==1.23.2" if legacy else "onnxruntime==1.32.0"]
    if model == "catboost":
        return ["catboost==1.2.10"]
    if model != "xgboost":
        raise ValueError("Unknown CPU estimator.")
    dist = "xgboost" if host["system"] == "Darwin" else "xgboost-cpu"
    version = "3.4.1" if _version(host["python"]) >= (3, 12) else "3.2.0"
    if host["system"] == "Linux" and _version(host["glibc"]) < (2, 28):
        version = "2.1.4"
    return [f"{dist}=={version}"]


def _private_python(model, root=None):
    if model not in OPTIONAL_CPU_MODELS:
        raise ValueError("Unknown CPU estimator.")
    tag = f"{sys.implementation.cache_tag}-{host_info()['arch']}"
    directory = (root or cache_root()) / "estimators-v1" / tag / model
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _environment():
    # Inherited pip settings such as PIP_TARGET must never redirect an install.
    env = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")
           and k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(PIP_CONFIG_FILE=os.devnull, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    return env


def estimator_env(model, env):
    """Allow only XGBoost child processes to reuse the core sklearn wheel's OpenMP."""
    if model != "xgboost" or sys.platform != "darwin":
        return env
    spec = find_spec("sklearn")
    if not spec or not spec.origin:
        return env
    folder = Path(spec.origin).resolve().parent / ".dylibs"
    if not (folder / "libomp.dylib").is_file() or os.pathsep in str(folder):
        return env
    key = "DYLD_FALLBACK_LIBRARY_PATH"
    paths = [env[key]] if env.get(key) else []
    paths.append(str(folder))
    return {**env, key: os.pathsep.join(paths)}


_CHECK = """
import json, sys, re
sys.path.insert(0, sys.argv[2])
if len(sys.argv) > 3:
    from tabcompass import _worker
import numpy as np
if sys.argv[1] == 'custom_fm':
    import onnx, onnxruntime as ort
    from onnx.external_data_helper import _get_all_tensors
    for package, minimum in ((onnx, (1, 17)), (ort, (1, 20))):
        version = tuple(map(int, re.findall('[0-9]+', package.__version__)[:2]))
        if not minimum <= version < (2,):
            raise RuntimeError("Unsupported version of " + package.__name__)
    helper = onnx.helper
    shape = [1, 2]
    graph = helper.make_graph([helper.make_node('Identity', ['x'], ['y'])], 'cpu',
                              [helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, shape)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=['CPUExecutionProvider'])
    x = np.array([[0, 1]], dtype=np.float32)
    if not np.array_equal(session.run(['y'], {'x': x})[0], x):
        raise RuntimeError('ONNX Runtime CPU check failed.')
    print(json.dumps(str(ort.__version__)))
    sys.exit(0)
if sys.argv[1] == 'xgboost':
    from xgboost import __version__, XGBClassifier as Classifier, XGBRegressor as Regressor
    settings = dict(n_estimators=2, n_jobs=1, max_depth=2, tree_method='hist')
    bounds = ((2, 1), (4,))
else:
    from catboost import __version__, CatBoostClassifier as Classifier, CatBoostRegressor as Regressor
    settings = dict(iterations=2, depth=2, thread_count=1, allow_writing_files=False, verbose=False)
    bounds = ((1, 2, 7), (2,))
if not bounds[0] <= tuple(map(int, re.findall('[0-9]+', __version__)[:3])) < bounds[1]:
    raise RuntimeError("Unsupported estimator version " + __version__)
x = np.arange(32, dtype=float).reshape(16, 2)
y = np.arange(16)
proba = Classifier(**settings).fit(x, y % 2).predict_proba(x[:2])
pred = Regressor(**settings).fit(x, y).predict(x[:2])
if proba.shape != (2, 2) or pred.shape != (2,) or not np.isfinite(proba).all() or not np.isfinite(pred).all():
    raise RuntimeError('The CPU test produced invalid predictions.')
print(json.dumps(str(__version__)))
"""


@lru_cache(maxsize=32)
def _probe(model, executable, stamp, interval):
    # A broken native import, including a process-level crash, must not take
    # down the workbench. Limit cold launches and keep the check offline.
    private = executable != Path(sys.executable)
    args = [model, str(Path(__file__).resolve().parents[1])]
    if private:
        args.append("private")
    try:
        proc = run_probe(executable, _CHECK, args, env=estimator_env(model, _environment()), isolated=private)
        if proc.returncode or not proc.stdout.strip():
            return "", proc.stdout[-2500:] or f"Worker exited with code {proc.returncode}"
        return json.loads(proc.stdout.strip().splitlines()[-1]), ""
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        return "", str(exc)


def _resolve(model):
    from ._storage_home import read_roots
    candidates = [_private_python(model, root) for root in read_roots(cache_root())]
    error = ""
    with _CHECK_LOCK:
        for exe in (*candidates, Path(sys.executable)):
            try:
                if exe in candidates:
                    if not exe.is_file() or not (exe.parent.parent / "pyvenv.cfg").is_file():
                        continue
                    stamp = exe.stat().st_mtime_ns
                else:
                    spec = find_spec("onnxruntime" if model == "custom_fm" else model)
                    if not spec:
                        continue
                    stamp = Path(spec.origin).stat().st_mtime_ns if spec.origin else 0
                version, failure = _probe(model, exe, stamp, int(monotonic() // 300))
                if version:
                    return exe, version, ""
                error = error or failure
            except (ValueError, OSError, ImportError) as exc:
                error = error or str(exc)
    return None, "", error


# Probe in a child of the selected interpreter. Never load OpenMP into the
# server or change its dyld settings. Importing and fitting XGBoost remains decisive.
_MAC_OMP = """
import ctypes, os, pathlib, platform, sys
prefix = "/opt/homebrew" if platform.machine() == "arm64" else "/usr/local"
locations = [pathlib.Path(sys.prefix)/"lib", pathlib.Path(sys.base_prefix)/"lib",
             pathlib.Path(prefix)/"opt"/"libomp"/"lib", pathlib.Path(prefix)/"lib"]
locations.extend(pathlib.Path(p) for p in os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "").split(os.pathsep) if p)
state = "missing"
for folder in dict.fromkeys(locations):
    path = folder / "libomp.dylib"
    if not path.is_file():
        continue
    try:
        ctypes.CDLL(str(path))
    except OSError:
        state = "unloadable"
    else:
        state = "found"
        break
print(state)
"""


def xgboost_preflight():
    host = host_info()
    if host["system"] != "Darwin":
        return {}
    private = _private_python("xgboost")
    exe = private if private.is_file() and (private.parent.parent / "pyvenv.cfg").is_file() else sys.executable
    try:
        result = run_probe(exe, _MAC_OMP, env=estimator_env("xgboost", _environment()), timeout=6)
        state = result.stdout.strip() if not result.returncode else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        state = "unknown"
    label = f"Python {host['python']} · {host['arch']} · "
    if state == "found":
        zh = "已检测到可加载的 OpenMP。安装后将试运行 XGBoost。"
        en = "OpenMP loaded in a separate check. Setup will also test XGBoost."
    elif state in ("missing", "unloadable"):
        zh = ("常用路径中未找到 libomp。" if state == "missing" else "无法加载 libomp，请核对处理器架构。")
        en = ("No libomp found in standard locations. " if state == "missing" else
              "Could not load libomp. Check the architecture. ")
        zh += "若使用同架构 Homebrew，可运行 brew install libomp，然后重试。使用 Conda 时请检查当前 Python 对应环境的 OpenMP。"
        en += ("With matching Homebrew, run brew install libomp and retry. "
               "For Conda, check OpenMP in the environment providing this Python.")
    else:
        state = "unknown"
        zh = "未能确认 OpenMP 状态。请查看安装后的 XGBoost 试运行结果。"
        en = "OpenMP check inconclusive. Review the XGBoost test after setup."
    return dict(openmp=state, install_hint=label + en, install_hint_zh=label + zh)


def _hint(model, error, lang, host):
    text = error.lower()
    if "wrong architecture" in text or "incompatible architecture" in text:
        return ("Python 与依赖库的架构不一致。请使用与 Python 相同架构的软件包。" if lang == "zh" else
                "Python and a native library use different architectures. Match the library to your Python.")
    if host["system"] == "Darwin" and ("libomp" in text or "openmp" in text):
        return ("无法载入 OpenMP。请确认 Homebrew 与 Python 的架构一致，运行 brew install libomp 后重试。" if lang == "zh" else
                "OpenMP could not load. Match Homebrew to your Python architecture, run brew install libomp and retry.")
    if host["system"] == "Windows" and any(part in text for part in ("dll", "vcruntime", "winerror 126")):
        return ("无法载入动态库。请检查与 Python 架构对应的 Microsoft Visual C++ 运行库。" if lang == "zh" else
                "A DLL failed to load. Check the Microsoft Visual C++ Redistributable for your Python architecture.")
    if "no matching distribution" in text or "could not find a version" in text:
        return ("没有找到兼容的预编译包，请检查 Python 版本、操作系统和网络连接。" if lang == "zh" else
                "No matching binary was found. Check the Python version, operating system and network connection.")
    if "no space left" in text or "winerror 112" in text:
        return "磁盘空间不足。请先释放空间。" if lang == "zh" else "Free some disk space and try again."
    if "ensurepip" in text or "no module named venv" in text:
        return ("请先安装与 Python 版本匹配的 venv 模块。" if lang == "zh" else
                "Install the venv module for your Python version first.")
    if any(word in text for word in ("certificate", "connection", "timed out", "proxyerror")):
        return ("连接超时或证书验证失败。请检查网络和代理设置后重试。" if lang == "zh" else
                "Check your network connection, proxy and certificates, then retry.")
    return (f"{model} 未通过本机验证。请检查依赖后重试。" if lang == "zh" else
            f"{model} failed local verification. Check the dependencies and retry.")


def cpu_runtime(model):
    """Resolve only. Evaluations and predictions must never trigger pip."""
    exe, _, error = _resolve(model)
    if exe:
        return exe
    reason = _hint(model, error, "en", host_info()) if error else ""
    raise RuntimeError(f"Prepare {model} in the model library before running. {reason}".strip())


def cpu_status(model, lang="en"):
    host = host_info()
    exe, version, error = _resolve(model)
    status = dict(ready=bool(exe), device="cpu", version=version, install_spec=" ".join(_packages(model, host)))
    if not exe:
        if model == "xgboost" and host["system"] == "Darwin":
            status["install_hint"] = ("macOS 上的 XGBoost 使用 CPU。安装时自动查找并复用 OpenMP。"
                                      if lang == "zh" else
                                      "XGBoost uses CPU on macOS. Setup automatically checks for and reuses OpenMP.")
        requirement = installer_requirement(model, host=host)
        if requirement:
            status["requires_platform"] = requirement
        if error:
            status["diagnostic"] = _hint(model, error, lang, host)
    return status


def add_platform_status(statuses, task, device, lang="en", *, include_cpu_models=True):
    """Enrich a /models response; this path never installs or downloads."""
    if include_cpu_models:
        for model in OPTIONAL_CPU_MODELS:
            statuses[model] = cpu_status(model, lang)
    for model in TORCH_MODELS.intersection(statuses):
        state = statuses[model]
        if not state.get("ready") and not state.get("backend_ready"):
            requirement = installer_requirement(model, state.get("device", device))
            if requirement:
                state["requires_platform"] = requirement
    from ._runtime import MPS_MODELS, TABPFN_MPS
    return dict(host_info(), metal_models=sorted(MPS_MODELS | TABPFN_MPS))


def _run_install(args, timeout):
    from ._shared_deps import installer_env
    from ._setup_progress import run_setup
    proc = run_setup(args, env=installer_env(_environment(), args), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    if proc.returncode:
        raise RuntimeError((proc.stderr or proc.stdout)[-2500:].strip() or f"Exit {proc.returncode}")


@using_models
def prepare_cpu(model):
    """Keep estimator-specific wheels private and reuse compatible numerical wheels."""
    from ._tables import _language
    lang = _language()
    # A library may have been installed since the last failed import. Retry
    # without waiting for the general five-minute status cache to expire.
    if model == "xgboost" and host_info()["system"] == "Darwin":
        _probe.cache_clear()
    current = cpu_status(model, lang)
    if current["ready"]:
        return current
    if current.get("requires_platform"):
        label = "运行环境要求 " if lang == "zh" else "Requires "
        raise ValueError(label + current["requires_platform"])
    exe = _private_python(model)
    prefix = exe.parent.parent
    if prefix.resolve() in (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()):
        raise RuntimeError("Choose a separate cache for the private estimator environment.")
    with setup_lock(prefix.parent / (model + "-setup")):
        try:
            if not exe.is_file():
                _run_install([sys.executable, "-I", "-m", "venv", str(prefix)], 120)
            from ._shared_deps import attach, verify_environment
            folder = verify_environment(exe, cache_root())
            dependencies = ["numpy>=1.24,<3", "pandas>=2,<4", "scikit-learn>=1.4,<2", "scipy>=1.10,<2",
                            "flask>=3.1,<4", "psutil>=5.9"]
            pip = [str(exe), "-I", "-m", "pip", "--isolated", "--require-virtualenv",
                   "--no-input", "--disable-pip-version-check", "--no-cache-dir", "install", "--no-compile",
                   "--only-binary=:all:", "--index-url", "https://pypi.org/simple"]
            if not any(folder.glob("numpy-*.dist-info")):
                attach(cache_root(), prefix, lambda args: _run_install([*pip, *args], 900))
            _run_install([*pip, *dependencies, *_packages(model, host_info())], 900)
            from ._setup_progress import report
            report("verifying")
            _probe.cache_clear()
            interpreter, _, error = _resolve(model)
            if interpreter is None:
                raise RuntimeError(error)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            _probe.cache_clear()
            summary = _hint(model, str(exc), lang, host_info())
            detail = re.sub(r"https?://[^\s]+", "[URL]", str(exc))[-1200:]
            raise RuntimeError(f"{summary}\n{detail}") from exc
    return cpu_status(model, lang)


def import_custom_fm(path, cache_dir=None):
    """Validate uploaded ONNX graphs outside the web process using the verified interpreter."""
    from ._tables import _text
    try:
        exe = cpu_runtime("custom_fm")
    except RuntimeError as exc:
        raise ValueError(_text("请先在「上传自己的模型」中安装并验证 ONNX 环境。",
                               "Set up ONNX Runtime under Import your model first.")) from exc
    script = ("import json, sys; sys.path.insert(0, sys.argv[1]); "
              "from tabcompass.custom_fm import import_custom_fm; "
              "print(json.dumps(import_custom_fm(sys.argv[2], sys.argv[3])))")
    args = [str(Path(__file__).resolve().parents[1]), str(Path(path).resolve()), str(cache_root(cache_dir))]
    try:
        proc = run_probe(exe, script, args, env=_environment(), timeout=120, isolated=exe != Path(sys.executable))
    except subprocess.TimeoutExpired as exc:
        raise ValueError(_text("ONNX 文件验证超时。", "ONNX validation timed out.")) from exc
    if proc.returncode or not proc.stdout.strip():
        message = proc.stdout.strip().splitlines()
        detail = message[-1][:500] if message else ""
        if "DecodeError" in detail or "parsing message" in detail:
            raise ValueError(_text("无法读取模型。请确认选择的是完整的 .onnx 文件。",
                                   "The model could not be read. Choose a complete .onnx file."))
        reason = _text("ONNX 文件未通过验证。", "ONNX validation failed.")
        raise ValueError(f"{reason} {detail}".strip())
    return json.loads(proc.stdout.strip().splitlines()[-1])
