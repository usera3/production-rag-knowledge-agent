from __future__ import annotations

import logging

from .config import SETTINGS


class TraceIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "trace_id"):
            record.trace_id = "-"
        return True


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, SETTINGS.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s trace_id=%(trace_id)s %(message)s",
    )
    root = logging.getLogger()
    trace_filter = TraceIdFilter()
    if not any(isinstance(filter_, TraceIdFilter) for filter_ in root.filters):
        root.addFilter(trace_filter)
    for handler in root.handlers:
        if not any(isinstance(filter_, TraceIdFilter) for filter_ in handler.filters):
            handler.addFilter(trace_filter)
    logging.getLogger("jieba").setLevel(logging.WARNING)


class TraceAdapter(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        extra = kwargs.setdefault("extra", {})
        extra.setdefault("trace_id", self.extra.get("trace_id", "-"))
        return msg, kwargs


def get_logger(name: str, trace_id: str = "-") -> TraceAdapter:
    configure_logging()
    return TraceAdapter(logging.getLogger(name), {"trace_id": trace_id})
