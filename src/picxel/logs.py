"""Display the messages in the terminal and keep them in a file.

The same message has two forms:

    terminal   info    [checkpoint]: The checkpoint was saved.
    file       2026-12-24 06:12:03 | info    [checkpoint]: The checkpoint ...

Only the first word has a colour in the terminal.
"""

import sys
from pathlib import Path
from typing import Any

from loguru import logger
from tqdm import tqdm

# The colour of the first word tells how serious the message is.
COLOURS = {
    "DEBUG": "<cyan>",
    "INFO": "<blue>",
    "SUCCESS": "<green>",
    "WARNING": "<yellow>",
    "ERROR": "<red>",
    "CRITICAL": "<red><bold>",
}


def terminal_format(record: dict) -> str:
    """Describe a line of the terminal.

    Args:
        record: Details of the message, given by loguru.

    Returns:
        Model of the line, which loguru completes.
    """
    record["extra"]["word"] = record["level"].name.lower().ljust(7)
    if record["extra"].get("plain"):
        return "{message}\n"
    return (
        "<level>{extra[word]}</level> [{extra[part]}]: {message}\n{exception}"
    )


def file_format(record: dict) -> str:
    """Describe a line of the file: the same line, after the date and time.

    Args:
        record: Details of the message, given by loguru.

    Returns:
        Model of the line, which loguru completes.
    """
    return "{time:YYYY-MM-DD HH:mm:ss} | " + terminal_format(record).replace(
        "<level>", ""
    ).replace("</level>", "")


def write_above_bar(text: str) -> None:
    """Write a line without breaking the progress bar.

    Args:
        text: Complete line, with its end.
    """
    tqdm.write(text, file=sys.stderr, end="")


def start_logs(path: Path | None = None) -> None:
    """Send the messages to the terminal, and to a file if there is one.

    Args:
        path: File that receives the messages. New messages are added at the
            end, so a resumed training keeps its old messages.
    """
    logger.remove()
    logger.configure(extra={"part": "picxel", "plain": False})
    for name, colour in COLOURS.items():
        logger.level(name, color=colour)
    logger.add(
        write_above_bar,
        format=terminal_format,
        colorize=sys.stderr.isatty(),
        level="INFO",
    )
    if path is not None:
        logger.add(path, format=file_format, level="DEBUG", encoding="utf-8")


def get_logger(part: str) -> Any:
    """Return a logger that signs its messages.

    Args:
        part: Name between brackets, such as "train" or "checkpoint".

    Returns:
        A loguru logger.
    """
    return logger.bind(part=part)


def show_text(text: str) -> None:
    """Display a table without the first word and the brackets.

    Each line is sent alone, so each line of the file has its own time.

    Args:
        text: One or more lines.
    """
    for line in text.splitlines():
        logger.bind(plain=True).info("{}", line)
