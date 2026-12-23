"""Command line entry point shared by the console script and python -m tabcompass."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ._model_plan import (VERSIONS, DEFAULT_PFN, _key, _registry, _status,
                          model_plan, _execute, _requests)


def _size(n):
    return f"{n/1e9:.2f} GB" if n >= 1e9 else f"{n/1e6:.2f} MB" if n >= 1e6 else f"{n:,} B"


def _list(args):
    from .inference import UQ_MODELS
    from .model_access import MANUAL
    rows = []
    for key, meta in _registry().items():
        tasks = [t for t in meta["tasks"] if not args.task or args.task == t]
        if not tasks:
            continue
        row = dict(id=key, name=meta["name"], uq=key in UQ_MODELS)
        for task in tasks:
            state = _status(key, task, args.device)
            status = "built-in" if state.get("bundled") else state["device"] if state["ready"] else (
                "platform" if state.get("requires_platform") else "needs CUDA" if state.get("requires_cuda")
                and state.get("device") != "cuda" else "import" if key in MANUAL else "setup")
            row[task] = status
        if not args.ready or any(row[t] in ("built-in", "cpu", "cuda", "mps") for t in tasks):
            rows.append(row)
    if args.json:
        print(json.dumps(rows))
        return
    print(f"{'MODEL ID':<22} {'CLASSIFICATION':<16} {'REGRESSION':<14} {'UQ':<4} NAME")
    for row in rows:
        print(f"{row['id']:<22} {row.get('classification', '-'):<16} {row.get('regression', '-'):<14} "
              f"{'yes' if row['uq'] else '-':<4} {row['name']}")
    print("UQ = supported after regression setup. 'setup' = local installation required.")
    print("'import' = obtain authorized local files. Use tabcompass info MODEL or tabcompass network MODEL.")
    print("tabcompass install <model-id>  |  tabcompass storage  |  tabcompass run")
    print("tabpfn selects 3.5. Use --version to select another release.")


def _print_plan(plan):
    print(plan["id"] + "  " + plan["name"], flush=True)
    if plan.get("access"):
        print("  " + plan["access"]["en"])
        if plan["access"].get("encoder"):
            print("  Public text encoder:", plan["access"]["encoder"])
    if plan.get("install_hint"):
        print("  " + plan["install_hint"])
    if plan.get("terms"):
        print("  Review publisher terms before use:", plan["terms"])
    if plan["packages"]:
        print("  Adapter:", ", ".join(plan["packages"]))
    for t in plan["tasks"]:
        status = "ready" if t["ready"] else ("requires " + t["requirement"] if t["requirement"] else "setup")
        if t.get("needs_update"):
            status = "update required for this release"
        if t["ready"] and t.get("version_tracked") is False:
            status = "ready (legacy verification, release ID not recorded)"
        print(f"  {plan['id']} / {t['task']} / {t['device']}  {status}")
        if t.get("terms") and t["terms"] != plan.get("terms"):
            print("    Task terms:", t["terms"])
        if t["source"]:
            print("    " + t["source"] + ("  @ " + t["revision"] if t["revision"] else ""))
    if plan["shared_files"]:
        print("  The tasks share checkpoint files. Each shared file is needed only once.")
    for item in plan["files"]:
        estimate = _size(item["size"]) if item["size"] else "size unknown"
        location = item["name"] if plan.get("access", {}).get("manual") else item["url"]
        print("  " + ("local" if item["cached"] else "needed") + "  " + estimate + "  " + location)
        if item.get("sha256"):
            print("    SHA-256", item["sha256"])
    if plan["files"]:
        n = plan["estimated_bytes"]
        label = "  Required local files:" if plan["access"]["manual"] else "  Estimated additional checkpoint download:"
        print(label, _size(n) if n is not None else "unknown")
    if plan["manual"]:
        print("  Local import only. Use --weights with your authorized files. Missing dependencies install before local verification.")


def _network(args):
    from .model_access import check_model_network
    output = check_model_network(args.model, args.task, args.device, args.version)
    if args.json:
        print(json.dumps(output))
    else:
        print("Official download endpoints ·",output["id"])
        if output["proxy_configured"]:
            print("  A proxy is configured. This does not test a direct connection.")
        if output["custom_index"]:
            print("  An alternate pip index may be configured. Checks cover official hosts only.")
        for row in output["checks"]:
            print(f"  {row['kind']:16} {row['host']}  {row['status']} {row.get('http','')} ({row['ms']} ms)")
        if not output["checks"]:
            print("  No automatic download endpoint to check.")
        print("  " + output["access"]["en"])
        if output.get("terms"):
            print("  Publisher terms:",output["terms"])
        print("Anonymous HEAD requests only. A redirect cannot confirm a full download. Check account access for 401/403.")
    return int(any(row["status"] not in ("ok","redirect") for row in output["checks"]))


def _info(args):
    plan = model_plan(args.model, args.task, args.device, args.version)
    if args.json:
        print(json.dumps(plan))
    else:
        _print_plan(plan)
        print("Local preview only. Estimates exclude runtimes and helper files.")


def _install(args):
    keys = list(dict.fromkeys(_key(name, args.version) for name in args.models))
    if args.weights and len(keys) != 1:
        raise ValueError("Use --weights with just one model.")
    requests = [_requests(key, args.task, args.device, weights_path=args.weights) for key in keys]
    failed = False
    for key, _, tasks in requests:
        plan = model_plan(key, args.task, args.device, _lookup=_status)
        _print_plan(plan)
        if args.dry_run:
            continue

        last = {}
        def progress(event):
            if event["type"] == "setup":
                phase = event["phase"]
                name = event.get("artifact", "")
                done, total = event.get("received"), event.get("expected")
                # One line per 10% or 16 MiB if no total is available.
                boundary = (done * 10 // total if total else done // (16 * 2**20)) if done is not None else None
                key = phase, name, boundary, event.get("attempt")
                if last.get("key") != key:
                    last["key"] = key
                    size = (" " + _size(done)) if done is not None else ""
                    if total:
                        size += f" / {_size(total)} ({min(100, done * 100 // total)}%)"
                    print(f"    {phase.capitalize()} {name}{size}".rstrip(), flush=True)
            elif event["type"] == "prepare":
                print(f"  [{event['completed']+1}/{event['total']}] Checking {event['task']}...", flush=True)
            elif event["status"] in ("ready", "reused"):
                label = "already ready" if event["status"] == "reused" else "ready"
                print(f"  {event['task']} {label} on {event['device']}", flush=True)

        outcome = _execute(key, tasks, args.device, args.weights, progress, _status)
        if not outcome["ready"]:
            failed = True
            for item in outcome["results"]:
                if item["ready"]:
                    continue
                task = item["task"]
                print(f"  Setup failed for {key} ({task}): {item['message']}", file=sys.stderr)
                if plan["files"]:
                    print(f"  To import publisher files: tabcompass install {key} --task {task} "
                          "--weights <file-or-folder>", file=sys.stderr)
    if args.dry_run:
        print("Preview only. Estimates exclude runtimes and helper files.")
    return int(failed)


def _report(args):
    from ._release import release_info, diagnostics
    data = diagnostics() if args.command == "doctor" else release_info()
    if args.json:
        print(json.dumps(data))
    else:
        print(f"TabCompass {data['version']} ({data['channel']}) · {data['license']}")
        print("Catalog SHA-256", data["catalog_sha256"])
        if "python" in data:
            print("Python",data["python"],data["system"],data["architecture"],data["interpreter"])
            print("Model cache",data["cache"])
            print("Available disk space", _size(data["free_bytes"]) if data["free_bytes"] is not None else "unknown")
            print("Rscript on PATH",data["rscript"] or "optional, not found")
            print("Core packages",", ".join(k+" "+(v or "missing") for k,v in data["dependencies"].items()))
            if not data["writable_parent"]:
                print("Choose a writable TABBENCHR_CACHE_DIR before optional setup.")
            print("Use python -m pip check to verify installed dependencies.")
    return 0 if data.get("ok",True) else 1


def _versions(args):
    key = args.model.lower()
    entries = _registry()
    if key == "tabpfn":
        rows = [dict(release=tag, id=name, name=entries[name]["name"], default=tag==DEFAULT_PFN)
                for tag, name in VERSIONS.items()]
    else:
        from ._release import VERSION
        plan = model_plan(key, device="cpu")
        revisions = list(dict.fromkeys(t["revision"] for t in plan["tasks"] if t["revision"]))
        label = next((tag for tag, name in VERSIONS.items() if name == plan["id"]), None)
        if not label:
            label = plan["packages"][0] if plan["packages"] else "TabCompass " + VERSION
        rows = [dict(release=label, id=plan["id"], name=plan["name"], default=True,
                     packages=plan["packages"], revisions=revisions)]
    if args.json:
        print(json.dumps(rows))
        return
    print("Versions in this TabCompass release (no online lookup):")
    for row in rows:
        print(" *" if row["default"] else "  ",row["release"],row["id"],row["name"])
        for revision in row.get("revisions", []):
            print("    Checkpoint revision:",revision)
    print("Use tabcompass info <id> to see tasks and files. * = default.")


def _storage(args):
    from ._model_storage import model_storage
    if args.set_home is not None:
        from ._storage_home import set_home
        path = set_home(args.set_home)
        note = "Restart TabCompass to use this folder. Existing files were not moved."
        print(json.dumps(dict(home=str(path), message=note)) if args.json else f"{path}\n{note}")
        return
    data = model_storage()
    if args.json:
        print(json.dumps(data))
        return
    print("New model downloads:", data["cache"])
    for location in data.get("locations", []):
        if location["previous"]:
            print("Previous location:", location["cache"], _size(location["bytes"]))
    print("Managed files:", _size(data["bytes"]), "  Shared dependencies:", _size(data["shared_bytes"]))
    print(f"{'LOCAL ENTRY':<31} {'RECLAIMABLE':>13}  SHARED WITH")
    for row in data["models"]:
        print(f"{row['id']:<31} {_size(row['bytes']):>13}  {', '.join(row['shared']) or '-'}")
    print("Estimates exclude shared files still in use. Preview with tabcompass remove <id> --dry-run.")


def _remove(args):
    from ._model_storage import removal_plan, remove_model
    raw = args.model.lower()
    key = raw if raw.startswith(("runtime-", "unused-", "old-")) else _key(raw, args.version)
    if key == "mlp":
        raise ValueError("MLP uses the shared PyTorch runtime. See tabcompass storage for runtime IDs.")
    plan = removal_plan(key)
    if plan.get("cache"):
        print(plan["cache"])
    print(f"{key}: approximately {_size(plan['bytes'])} in {plan['files']} files.")
    for path in plan["paths"]:
        print("  " + path)
    if plan["shared"]:
        print("Keeping dependencies also used by:", ", ".join(plan["shared"]))
    if plan["runtimes"]:
        print("Keeping PyTorch runtimes:", ", ".join(plan["runtimes"]))
    if key.split(":")[-1] in ("runtime-cpu", "runtime-cuda"):
        print("This removes the shared PyTorch runtime used by MLP and any legacy adapters on this device.")
    print("Includes other tasks at the listed location. Uploaded originals and experiments stay on disk.")
    if args.dry_run:
        return
    if not args.yes:
        if not sys.stdin.isatty():
            raise ValueError("Non-interactive removal requires --yes. Preview with --dry-run.")
        if input("Remove these local files? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Cancelled.")
            return
    remove_model(key, plan["token"])
    print("Removed", key)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    help_request = bool(argv and argv[0] == "help")
    if help_request:
        argv = argv[1:] + ["--help"]
    if not argv or argv[0] == "run" or (argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version")):
        from .web import main as serve
        try:
            return serve(argv[1:] if argv and argv[0] == "run" else argv)
        except (RuntimeError, OSError) as exc:
            print("TabCompass:", exc, file=sys.stderr)
            return 1
    from ._release import VERSION
    parser = argparse.ArgumentParser(prog="tabcompass", description="Local tabular model workbench",
        epilog="Start with tabcompass models, tabcompass info tabicl, then tabcompass run. "
               "Both supported tasks are prepared together by default. Use tabcompass help install for examples.")
    parser.add_argument("--version", action="version", version="TabCompass " + VERSION)
    sub = parser.add_subparsers(required=True,dest="command")
    sub.add_parser("help", help="Show general help or help for one command")
    sub.add_parser("run", help="Start the workbench (run --help for launch options)")
    for cmd, caption in (("version","Show the package version and catalog ID"),
                         ("doctor","Inspect local dependencies, disk space and cache settings")):
        item = sub.add_parser(cmd, help=caption)
        item.set_defaults(action=_report)
        item.add_argument("--json",action="store_true")
    versions = sub.add_parser("versions",help="List model releases supported by this package")
    versions.add_argument("model",nargs="?",default="tabpfn")
    versions.add_argument("--json",action="store_true")
    versions.set_defaults(action=_versions)
    models = sub.add_parser("models", help="List all models and readiness by task")
    models.set_defaults(action=_list)
    models.add_argument("--ready", action="store_true", help="Only ready or built-in methods")
    models.add_argument("--json", action="store_true")
    info = sub.add_parser("info",help="Preview model files, licensing links, tasks and sizes offline")
    info.add_argument("model",metavar="MODEL")
    info.add_argument("--json",action="store_true")
    info.set_defaults(action=_info)
    network = sub.add_parser("network",help="Check official download origins without downloading weights")
    network.add_argument("model",metavar="MODEL")
    network.add_argument("--json",action="store_true")
    network.set_defaults(action=_network)
    install = sub.add_parser("install",aliases=["update"],help="Install selected model releases or complete missing tasks",
        description="Use this package's pinned releases. Ready tasks are skipped. Other versions stay installed. "
                    "The update alias never checks upstream for untested weights or upgrades TabCompass itself.",
        epilog="Examples: tabcompass install tabicl tabdpt --dry-run | tabcompass install tabpfn --version 3.5 --weights FILE "
               "| tabcompass install tabicl --task regression")
    install.set_defaults(action=_install)
    install.add_argument("models", nargs="+", metavar="MODEL")
    install.add_argument("--weights",type=Path, help="Official checkpoint or directory")
    storage = sub.add_parser("storage",help="Show local disk use and removable entries")
    storage.add_argument("--json",action="store_true")
    storage.add_argument("--set-home", type=Path, metavar="DIRECTORY",
                         help="Save a private absolute directory for future downloads and launchers. Restart to apply.")
    storage.set_defaults(action=_storage)
    remove = sub.add_parser("remove",aliases=["uninstall"],help="Remove managed files after confirmation")
    remove.add_argument("model",metavar="ID")
    remove.add_argument("-y","--yes",action="store_true",help="Confirm this removal without prompting")
    remove.set_defaults(action=_remove)
    for item in (models, install, info, network):
        item.add_argument("--device",choices=("auto","cpu","cuda","mps"),default="auto")
        item.add_argument("--task",choices=("classification","regression") if item==models else
                          ("classification","regression","both"),help="Default: all supported tasks")
    for item in (info,install,remove,network):
        item.add_argument("--version",choices=VERSIONS,help="TabPFN release (default 3.5)")
    for item in (install,remove):
        item.add_argument("--dry-run",action="store_true",help="Preview without changing model files")
    from ._analysis_cli import register
    register(sub)
    args=parser.parse_args(argv)
    try:
        if getattr(args, "output", None) and args.output.exists():
            raise ValueError(f"Output already exists: {args.output}. Choose a new file.")
        return args.action(args) or 0
    except (ValueError, RuntimeError, OSError, EOFError, ImportError, subprocess.SubprocessError) as exc:
        print("TabCompass:",exc,file=sys.stderr)
        return 1
