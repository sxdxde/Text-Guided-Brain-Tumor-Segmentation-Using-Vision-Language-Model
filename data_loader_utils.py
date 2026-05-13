import importlib.util, sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "data_loader", Path(__file__).parent / "02_data_loader.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
sys.modules["data_loader"] = _mod

BraTSMultimodalDataset = _mod.BraTSMultimodalDataset
build_patient_split_samples = _mod.build_patient_split_samples
get_dataloaders = _mod.get_dataloaders
get_text_for_patient = _mod.get_text_for_patient
PLACEHOLDER_TEXT = _mod.PLACEHOLDER_TEXT
