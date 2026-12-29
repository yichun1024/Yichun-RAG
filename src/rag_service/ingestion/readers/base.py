"""Reader base class and text decoding helpers."""

from abc import ABC, abstractmethod
from pathlib import Path

from charset_normalizer import from_bytes

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ParsedDocument


def decode_text(data: bytes) -> tuple[str, str]:
    """Decode bytes into text, auto-detecting common encodings (UTF-8/UTF-16/GBK)."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    best = from_bytes(data).best()
    if best is not None:
        return str(best), (best.encoding or "unknown").lower()
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


class BaseReader(ABC):
    """A reader turns raw bytes of one source format into parsed documents."""

    extensions: tuple[str, ...] = ()
    file_type: str = "unknown"

    def supports(self, extension: str) -> bool:
        return extension.lower() in self.extensions

    @abstractmethod
    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        """Parse raw bytes. Implementations must not perform network or disk I/O."""

    def read_file(self, path: str | Path) -> list[ParsedDocument]:
        file_path = Path(path)
        if not file_path.is_file():
            raise BadRequestError(f"File not found: {file_path}")
        return self.read(file_path.read_bytes(), file_path.name)
