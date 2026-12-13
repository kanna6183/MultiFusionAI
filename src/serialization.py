"""Portable Joblib serialization helpers for YieldFusionAI artifacts."""

from pathlib import Path
import joblib
import joblib.numpy_pickle as npk

from .feature_engineering import MutualInfoScoreFunc, baseline_mutual_information


class PortableUnpickler(npk.NumpyUnpickler):
    """Unpickler that maps legacy __main__ scorers to importable module symbols."""

    _LEGACY_SYMBOL_MAP = {
        ("__main__", "_baseline_mutual_information"): baseline_mutual_information,
    }

    def find_class(self, module, name):
        target = self._LEGACY_SYMBOL_MAP.get((module, name))
        if target is not None:
            return target
        return super().find_class(module, name)


def load_joblib_artifact(path):
    """Load a Joblib artifact, falling back cleanly for legacy __main__ references."""
    path = Path(path)
    try:
        return joblib.load(path)
    except AttributeError as exc:
        if "_baseline_mutual_information" not in str(exc):
            raise
    with open(path, "rb") as handle:
        with npk._validate_fileobject_and_memmap(handle, str(path), None) as (
            file_obj,
            validated_mmap_mode,
        ):
            if isinstance(file_obj, str):
                return npk.load_compatibility(file_obj)
            return PortableUnpickler(
                str(path),
                file_obj,
                ensure_native_byte_order=True,
                mmap_mode=validated_mmap_mode,
            ).load()


def export_portable_baseline_artifacts(models_dir, output_dir, random_state=42):
    """Create separately named portable copies of legacy baseline .joblib pipelines."""
    models_dir = Path(models_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = {}
    for filename in (
        "randomforest_baseline.joblib",
        "svr_baseline.joblib",
        "xgboost_baseline.joblib",
    ):
        src_path = models_dir / filename
        if not src_path.is_file():
            continue
        pipeline = load_joblib_artifact(src_path)
        if hasattr(pipeline, "named_steps") and "select_features" in pipeline.named_steps:
            pipeline.named_steps["select_features"].score_func = MutualInfoScoreFunc(
                random_state=random_state
            )
        dst_name = filename.replace(".joblib", "_portable.joblib")
        dst_path = output_dir / dst_name
        joblib.dump(pipeline, dst_path)
        exported[filename] = dst_path
    return exported
