"""Защитные механизмы: недоверенное содержимое и prompt injection."""

from assistant.core.security.injection import (
    InjectionScan,
    Severity,
    annotate_untrusted,
    describe_codes,
    describe_reasons,
    log_detection,
    normalize_text,
    scan_injection,
)

__all__ = [
    "InjectionScan",
    "Severity",
    "annotate_untrusted",
    "describe_codes",
    "describe_reasons",
    "log_detection",
    "normalize_text",
    "scan_injection",
]
