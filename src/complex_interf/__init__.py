"""Complex interferometry diagnostics package (plasma magnetic fields, plasma density, gas jets)."""

from complex_interf.config import PipelineConfig, load_config
from complex_interf.constants import PhysicsConstants
from complex_interf.pipeline import PipelineResult, export_results, run_pipeline
from complex_interf.synthetic import ComparisonMetrics, compare_fields, generate_synthetic_benchmark

__version__ = "0.1.0"

__all__ = [
    "ComparisonMetrics",
    "PhysicsConstants",
    "PipelineConfig",
    "PipelineResult",
    "compare_fields",
    "export_results",
    "generate_synthetic_benchmark",
    "load_config",
    "run_pipeline",
]
