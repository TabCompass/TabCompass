"""Local evaluation APIs. Defer numerical imports until the caller needs them."""
from importlib import import_module

from ._release import VERSION as __version__


_EXPORTS = {
    "check_model_network": ("model_access", "check_model_network"),
    "model_plan": ("_model_plan", "model_plan"),
    "prepare_model": ("_model_plan", "prepare_model"),
    "release_info": ("_release", "release_info"),
    "diagnostics": ("_release", "diagnostics"),
    "run_benchmark": ("benchmark", "run_benchmark"),
    "predict_new_data": ("prediction", "predict_new_data"),
    "make_recipe": ("prediction", "make_recipe"),
    "interpret_model": ("interpretation", "interpret_model"),
    "inspect_data": ("data_checks", "inspect_data"),
    "compare_data": ("data_checks", "compare_data"),
    "prepare_catalog_model": ("catalog_adapters", "prepare_catalog_model"),
    "run_tabcuq": ("inference", "run_tabcuq"),
    "run_split_conformal": ("inference", "run_split_conformal"),
    "model_library": ("datasets", "model_library"),
    "model_storage": ("_model_storage", "model_storage"),
    "removal_plan": ("_model_storage", "removal_plan"),
    "remove_model": ("_model_storage", "remove_model"),
    "tab_dataset": ("datasets", "tab_dataset"),
    "download_dataset": ("datasets", "download_dataset"),
    "remove_dataset": ("datasets", "remove_dataset"),
    "tab_datasets": ("datasets", "tab_datasets"),
    "export_custom_mlp": ("custom_mlp", "export_custom_mlp"),
    "import_custom_mlp": ("custom_mlp", "import_custom_mlp"),
    "prepare_tabm": ("tabm_adapter", "prepare"),
    "device_options": ("foundation", "device_options"),
    "foundation_status": ("foundation", "foundation_status"),
    "model_cards": ("foundation", "model_cards"),
    "prepare_foundation": ("foundation", "prepare_foundation"),
    "prepare_runtime": ("foundation", "prepare_runtime"),
    "read_table": ("_tables", "read_table"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attr = _EXPORTS[name]
    value = getattr(import_module("." + module, __name__), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
