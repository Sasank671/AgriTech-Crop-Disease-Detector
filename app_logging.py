"""
Structured JSON logging for the ELK stack.

Every log line is a single JSON object on stdout. In Kubernetes, Filebeat tails
the container log files and ships them to Logstash, which parses the JSON and
indexes it in Elasticsearch (index: krishiai-logs-*). Kibana can then chart
fields such as `prediction.class`, `prediction.confidence` or
`http.duration_ms` directly, with no regex parsing.

Use `extra=` to attach structured fields:
    logger.info("prediction", extra={"event": "prediction", "prediction": {...}})

Set LOG_FORMAT=text for human-readable logs during local development.
"""

import json
import logging
import os
import socket
import sys
from datetime import datetime, timezone

APP_VERSION = os.getenv("APP_VERSION", "dev")
POD_NAME = os.getenv("POD_NAME") or socket.gethostname()

# Attributes every LogRecord has; anything else on the record came from `extra=`.
_RESERVED = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName", "color_message"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        doc = {
            "@timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": "krishiai",
            "app_version": APP_VERSION,
            "pod": POD_NAME,
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                doc[key] = value
        if record.exc_info:
            doc["error"] = {"stack": self.formatException(record.exc_info)}
        return json.dumps(doc, default=str, ensure_ascii=False)


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    if os.getenv("LOG_FORMAT", "json").lower() == "text":
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    else:
        handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

    # Route uvicorn's own logs through the same JSON handler. Its access log is
    # replaced by the richer request middleware in main.py.
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").disabled = True
