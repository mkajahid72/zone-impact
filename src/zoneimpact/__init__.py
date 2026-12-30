"""zoneimpact: economic impact estimation for economic zones and industrial parks."""

from .did import (
    DiDResult,
    EventStudyResult,
    Panel,
    PanelError,
    did,
    event_study,
    load_panel,
    ols_cluster,
    panel_from_records,
)
from .fiscal import fiscal_summary, validate_tax_rates
from .io_model import ImpactResult, InputOutputError, IOModel, io_from_dict, load_io

__version__ = "0.1.0"

__all__ = [
    "DiDResult",
    "EventStudyResult",
    "IOModel",
    "ImpactResult",
    "InputOutputError",
    "Panel",
    "PanelError",
    "did",
    "event_study",
    "fiscal_summary",
    "io_from_dict",
    "load_io",
    "load_panel",
    "ols_cluster",
    "panel_from_records",
    "validate_tax_rates",
    "__version__",
]
