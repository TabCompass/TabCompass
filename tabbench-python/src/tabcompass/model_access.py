"""Local setup policy and an explicit, anonymous network check.

The check accepts a catalog ID, never a URL. It makes only HTTPS HEAD requests
to trusted publisher infrastructure, without credentials, response bodies or
redirects. Import, startup, info and dry-run never invoke the check.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import ssl
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, getproxies

# The only models permitted to fetch their primary checkpoints automatically.
# All other pretrained releases must come from the user or a verified local cache.
LIMITED = frozenset({"tabpfn_2_5", "tabpfn_2_6", "tabpfn_3", "tabpfn_3_5",
                     "tabpfn_3_5_fast", "causilo_1_5"})
MANUAL = LIMITED | {"tabpfn_v2", "sap_rpt_1_oss"}
# Output restrictions are independent of how weights are acquired.
REVIEW_STACKING = frozenset(key for key in LIMITED if key.startswith("tabpfn_"))
OPEN = {
    "tabforestpfn":"MIT",
    "tabicl":"BSD-3-Clause", "tabdpt":"Apache-2.0",
    "kumo":"OpenMDW-1.1", "kumo_medium":"OpenMDW-1.1", "kumo_large":"OpenMDW-1.1",
    "lightpfn_2":"Apache-2.0", "tabsil_1_5":"Apache-2.0",
    "firepfn":"BSD-3-Clause + OpenMDW-1.1",
    "tabpfnmix_1_0":"Apache-2.0", "mitra_v2":"Apache-2.0",
}


# Publisher revisions reviewed for redistribution. Changing a model card, repo
# or runtime dependency alone must never grant permission for a new checkpoint.
_KUMO = {("nvidia/Kumo-Tabular", "c5893d418e162b9f841ae179dc767afefff73831")}
_APPROVED = {
    "tabforestpfn": {("FelixdenBreejen/TabForestPFN", "9c7138857460a25f86d20034cb034a7abf4230ac")},
    "kumo": _KUMO, "kumo_large": _KUMO, "kumo_medium": _KUMO,
    "tabicl": {("jingang/TabICL", "4dcd344ece2c00be9e831fdd35bed57b5ad83e19")},
    "tabdpt": {("Layer6/TabDPT", "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a")},
    "lightpfn_2": {("ueuegio/LightPFN", "9bada8372358f06ff6db9a4e283f59c6928929ba")},
    "tabsil_1_5": {("aiden-jeon/tabsil-1-5", "dc1cdfafecbb6e0483309c3e7cf05f4b39777778")},
    "firepfn": {("LUHAI/FirePFN", "c8316693a5d194eed061b16795769a60e4581ee7")},
    "mitra_v2": {("autogluon/mitra-classifier-2", "edada0d20759c58ada8c8605c25f22f6e98ea5f0"),
                 ("autogluon/mitra-regressor-2", "246c7d310fff04296a2388df5f448e3ffe809283")},
    "tabpfnmix_1_0": {("autogluon/tabpfn-mix-1.0-classifier", "80a938af912a56967e8a62b8d36efba98adc116c"),
                      ("autogluon/tabpfn-mix-1.0-regressor", "199e597bacb531081c7c16f3cce4d7987bb9062c")},
}


def approved_checkpoint(model, repo, revision):
    return model in OPEN and (repo, revision) in _APPROVED.get(model, ())


def _review_catalog():
    import json
    from pathlib import Path
    from . import _foundation_weights as fw, kumo
    data = Path(__file__).with_name("data")
    library = json.loads((data / "model_library.json").read_text("utf-8"))
    manifests = json.loads((data / "catalog_weights.json").read_text("utf-8"))
    dedicated = {
        "tabicl": {(fw.TABICL_REPO.removeprefix("https://huggingface.co/"), fw.ICL_REV)},
        "tabdpt": {(fw.TABDPT_REPO.removeprefix("https://huggingface.co/"), fw.DPT_REV)},
        "kumo": {(kumo.REPO, kumo.REV)},
    }
    for key in list(OPEN):
        releases = dedicated.get(key) or {(spec.get("repo"), spec.get("revision"))
                                          for spec in manifests.get(key, {}).values()}
        if not releases or releases != _APPROVED.get(key):
            del OPEN[key]
    return {entry["workbench_id"] for entry in library if entry["category"] == "foundation"} - OPEN.keys()


if __package__:
    MANUAL = MANUAL.union(_review_catalog())


# Public text encoders only. Never warm the installed model against a network.
ENCODERS = {
    "sap_rpt_1_oss": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
}


def policy(model):
    """Describe the pinned weights separately from the adapter code."""
    model = model.removeprefix("custom_")
    if model in OPEN:
        name = OPEN[model]
        mode, pair = "publisher", (
            f"权重条款为 {name}。从发布方下载到本机。再分发前请核对声明与署名要求。",
            f"Weight terms · {name}. Download from the publisher to this computer. Check notices and attribution before redistribution.")
    elif model == "tabpfn_v2":
        mode, name = "manual", "Prior Labs 1.1"
        pair = ("自行取得 v2 文件。仅内部评估免第 10 条署名。对外提供含原代码或权重的产品需附许可并显著标注 Built with PriorLabs-TabPFN。若用代码、权重或输出训练或改进模型并对外提供，模型名须以 TabPFN 开头。",
                "Obtain v2 files from the publisher. Internal testing is exempt from §10 attribution. Include the license and display Built with PriorLabs-TabPFN when sharing products containing the code or weights. Prefix the name of a shared AI model trained or improved with the code, weights or outputs with TabPFN.")
    elif model in LIMITED:
        mode = "manual"
        if model.startswith("tabpfn_"):
            name = "Prior Labs · Non-Commercial"
            pair = ("仅限符合条款的专业用户开展非商业、非生产测试或研究。不得用预测、概率等输出训练、微调或蒸馏竞争模型。默认不参与自动堆叠。商业、生产及对外托管服务（含免费 API）需另获许可。",
                    "Eligible professional users only. Use for non-commercial, non-production evaluation or research. Do not train, fine-tune or distill competing models with outputs such as predictions or probabilities. Excluded from automatic stacking. Commercial use, production and hosted services including free APIs require separate permission.")
        else:
            name = "Causilo · Non-Commercial"
            pair = ("仅限非商业研究和评估。可在学术交流中发表合规生成的结果。商业、生产、利用输出训练商用模型或对外托管服务（含免费 API）需另获许可。",
                    "For non-commercial research and evaluation. Compliant outputs may be shared in scholarly work. Commercial use, production, training commercial models with outputs and hosted services including free APIs require separate permission.")
    elif model == "sap_rpt_1_oss":
        mode, name = "gated", "Apache-2.0 · gated"
        pair = ("发布页标为 Apache-2.0。请本人登录发布方平台申请访问，获准后下载并导入文件。",
                "The publisher lists Apache-2.0. Sign in to request access, then download and import the approved files.")
    elif model in MANUAL:
        mode, name = "manual", "Check checkpoint terms"
        pair = ("当前权重的授权范围尚待确认。请先向发布方确认使用权限，再导入官方文件。代码许可与权重许可可能不同。",
                "The rights for this checkpoint need confirmation. Verify your use with the publisher before importing official files. Code and weight licenses can differ.")
    else:
        mode, name = "software", None
        pair = ("无需预训练权重。安装软件依赖时适用各自的许可。",
                "No pretrained weights are needed. Each software dependency has its own license.")
    if model in ENCODERS:
        encoder = ENCODERS[model][0]
        pair = (pair[0] + f" 首次导入会按需获取公开文本编码器 {encoder} 和分词文件。",
                pair[1] + f" First import may download the public {encoder} text encoder and tokenizer files.")
    return {"mode":mode, "license":name, "manual":model in MANUAL,
            "auto_stack":model.removeprefix("custom_") not in REVIEW_STACKING,
            "encoder":("https://huggingface.co/" + ENCODERS[model][0]) if model in ENCODERS else None,
            "zh":pair[0], "en":pair[1]}


def manual_message(model):
    return policy(model)["en"] + " Use --weights to select your local file or folder."


# Fixed, small representative Python wheel used only to test the file host.
_WHEEL = ("https://files.pythonhosted.org/packages/7f/9c/34f6962f9b9e9c71f6e5ed806e0d0ff"
          "03c9d1b0b2340088a0cf4bce09b18/flask-3.1.3-py3-none-any.whl")
_HOSTS = frozenset({"pypi.org","files.pythonhosted.org","download.pytorch.org",
                    "github.com","raw.githubusercontent.com","codeload.github.com",
                    "huggingface.co","drive.usercontent.google.com"})


def _targets(plan):
    from .catalog_adapters import OPTIONAL, CPU
    from .platform_support import host_info
    from ._runtime import BACKENDS
    key = plan["id"]
    group = OPTIONAL.get(key)
    if not (plan["packages"] or plan["files"]):
        return []
    targets = {"https://pypi.org/simple/":"index", _WHEEL:"packages"}
    if (key in BACKENDS or key == "mlp" or (group and group not in CPU)) and host_info()["system"] != "Darwin":
        flavor = ("cu130" if group == "causilo" else "cu128") if any(
            t["device"] == "cuda" for t in plan["tasks"]) else "cpu"
        targets[f"https://download.pytorch.org/whl/{flavor}/torch/"] = "torch"
    if group == "sap":
        targets["https://github.com/"] = "implementation"
        targets["https://codeload.github.com/"] = "implementation"
    if key == "saint":
        targets["https://raw.githubusercontent.com/"] = "implementation"
    if key == "mitra_v2" and any(t["task"]=="regression" for t in plan["tasks"]):
        targets["https://huggingface.co/autogluon/mitra-finetune"] = "implementation"
    if key not in OPEN:
        return [(kind, url) for url, kind in targets.items()]
    # One representative HEAD per task. Never follow a signed CDN URL.
    seen = set()
    for item in sorted(plan["files"], key=lambda f: -(f["size"] or 0)):
        if set(item["tasks"]) <= seen:
            continue
        seen.update(item["tasks"])
        targets[item["url"]] = "both" if len(item["tasks"])>1 else item["tasks"][0]
    return [(kind, url) for url,kind in targets.items()]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _head(target):
    kind, url = target
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc not in _HOSTS:
        raise ValueError("This download host is outside the supported catalog.")
    start = monotonic()
    row = {"kind":kind, "host":parsed.hostname}
    try:
        try:
            response = build_opener(_NoRedirect).open(
                Request(url, method="HEAD", headers={"User-Agent":"TabCompass-origin-check/1"}),
                timeout=5)
        except HTTPError as error:
            response = error
        with response:
            code = row["http"] = response.code
            row["status"] = ("ok" if 200 <= code < 300 else "redirect" if 300 <= code < 400 else
                             "access" if code in (401,403) else "proxy" if code == 407 else
                             "limited" if code == 429 else "head_unsupported" if code in (405,501)
                             else "http_error")
    except (OSError, URLError, TimeoutError) as error:
        reason = getattr(error,"reason",error)
        row["status"] = ("tls" if isinstance(reason,ssl.SSLError) else
                         "timeout" if isinstance(reason,TimeoutError) else "unreachable")
    row["ms"] = int((monotonic()-start)*1000)
    return row


def check_model_network(model, task=None, device="auto", version=None):
    """Opt-in anonymous HEAD checks. No files, credentials or examples are sent."""
    from ._model_plan import model_plan
    plan = model_plan(model, task, device, version)
    targets = _targets(plan)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_head,targets))
    return dict(id=plan["id"], checks=results, access=plan["access"], terms=plan["terms"],
                proxy_configured=bool(set(getproxies()).intersection({"http","https","all"})),
                custom_index=bool(os.environ.get("PIP_INDEX_URL") or os.environ.get("PIP_EXTRA_INDEX_URL")))
