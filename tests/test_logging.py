import logging
import os
from logging.handlers import TimedRotatingFileHandler

from bettertranslator.logging_setup import (
    RedactingFilter,
    RedactingFormatter,
    setup_logging,
)


def test_setup_logging_creates_daily_handler(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    root = logging.getLogger()
    setup_logging()
    setup_logging()
    handlers = [h for h in root.handlers if isinstance(h, TimedRotatingFileHandler)]
    try:
        assert len(handlers) == 1
        logging.getLogger("bettertranslator.test").info("hello-log-line")
        handlers[0].flush()
        assert (tmp_path / "logs" / "app.log").exists()
    finally:
        for handler in list(root.handlers):
            if isinstance(handler, TimedRotatingFileHandler):
                root.removeHandler(handler)
                handler.close()


def test_foreign_rotating_handler_does_not_block_setup(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    root = logging.getLogger()
    foreign = TimedRotatingFileHandler(tmp_path / "foreign.log", when="midnight")
    root.addHandler(foreign)
    own_path = os.path.abspath(str(tmp_path / "logs" / "app.log"))
    ours = []
    try:
        setup_logging()
        ours = [
            handler
            for handler in root.handlers
            if isinstance(handler, TimedRotatingFileHandler)
            and os.path.abspath(handler.baseFilename) == own_path
        ]
        assert len(ours) == 1
    finally:
        for handler in [foreign, *ours]:
            root.removeHandler(handler)
            handler.close()


def test_redacting_filter_masks_keys():
    record = logging.LogRecord(
        "test", logging.INFO, __file__, 1, "key sk-abcdef123456 leaked", None, None
    )
    RedactingFilter().filter(record)
    assert "sk-abcdef123456" not in record.getMessage()
    assert "sk-***" in record.getMessage()


def test_redacting_filter_masks_mapping_args():
    record = logging.LogRecord(
        "test",
        logging.INFO,
        __file__,
        1,
        "key %(key)s",
        ({"key": "sk-abcdef123456"},),
        None,
    )
    RedactingFilter().filter(record)
    assert "sk-abcdef123456" not in record.getMessage()
    assert record.getMessage() == "key sk-***"


def test_redacting_formatter_masks_exception_text():
    record = logging.LogRecord("test", logging.ERROR, __file__, 1, "boom", None, None)
    record.exc_text = "Traceback (most recent call last):\nValueError: sk-abcdef123456"
    output = RedactingFormatter("%(message)s").format(record)
    assert "sk-abcdef123456" not in output
    assert "sk-***" in output
