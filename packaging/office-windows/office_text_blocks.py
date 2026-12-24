"""Prepare the dedicated office process for text-only dashboard history."""

from hashlib import sha256
from textwrap import indent

BASE_SHA = "9c806cd45b9a1bb4053527010c3a98ffddbe7ab48bf953f07a5646d757a7ec87"
ANCHOR = b"                _interactive_office_worker(record)\n"
# These three files determine exactly what content_blocks produces for a
# built-in text HumanMessage and how the file middleware treats that result.
FILES = {
    "deepagents.middleware.filesystem": "9c215b3b841f44ae4b4af9d6302c7f7bc0f84c4ccb97169178ec962ab14d4025",
    "langchain_core.messages.base": "7398bb4db990af959df71dd81243e04b1a5f665602155a6f808271d910c4a62d",
    "langchain_core.messages.human": "5c2abfb7b9b2deab88dd0390e5c423f4ebf45be007db950286faad983ee7cee6",
}

_INSTALL = """def _office_plain_messages():
    from hashlib import sha256
    from importlib import import_module
    from pathlib import Path
    import sys

    packages = Path(sys.executable).parent.parent / "packages"
    for name, digest in _PINS_.items():
        source = packages.joinpath(*name.split(".")).with_suffix(".py")
        if (source.resolve(strict=True) != source
                or sha256(source.read_bytes()).hexdigest() != digest
                or Path(import_module(name).__file__) != source):
            raise RuntimeError("unexpected office message dependency")
    from deepagents.middleware import filesystem
    from langchain_core.messages.base import BaseMessage
    from langchain_core.messages.human import HumanMessage

    original = filesystem._scrub_message_multimodal_content
    plain_blocks = BaseMessage.content_blocks
    if (filesystem.HumanMessage is not HumanMessage or HumanMessage.content_blocks is not plain_blocks
            or original.__module__ != filesystem.__name__
            or original.__name__ != "_scrub_message_multimodal_content"
            or Path(original.__code__.co_filename) != Path(filesystem.__file__)):
        raise RuntimeError("unexpected office message conversion")

    def scrub(message, *, profile, tolerates_non_pdf_files):
        # The pinned property turns a non-empty str into one text block
        # and an empty str into no blocks. No file rule can match either.
        if (type(message) is HumanMessage and type(message.content) is str
                and HumanMessage.content_blocks is plain_blocks):
            return message
        return original(message, profile=profile, tolerates_non_pdf_files=tolerates_non_pdf_files)

    filesystem._scrub_message_multimodal_content = scrub

_office_plain_messages()
"""


def block() -> str:
    return _INSTALL.replace("_PINS_", repr(FILES))


def build(launcher: bytes) -> bytes:
    if sha256(launcher).hexdigest() != BASE_SHA or launcher.count(ANCHOR) != 1:
        raise ValueError("unexpected office launcher")
    # No changes to the installed distribution or any process outside this launcher.
    hook = block()
    result = launcher.replace(ANCHOR, ANCHOR + indent(hook, " " * 16).encode())
    compile(result, "office-web.py", "exec")
    return result
