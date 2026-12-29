"""JSON reader: flattens JSON payloads into readable text."""

import json
from typing import Any

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.readers.base import BaseReader, decode_text


class JsonReader(BaseReader):
    extensions = (".json", ".jsonl")
    file_type = "json"

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        text, encoding = decode_text(data)
        if file_name.lower().endswith(".jsonl"):
            records: list[Any] = []
            for line in text.splitlines():
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise BadRequestError(f"Invalid JSON line: {exc}") from exc
        else:
            try:
                payload: Any = json.loads(text)
            except json.JSONDecodeError as exc:
                raise BadRequestError(f"Invalid JSON: {exc}") from exc
            records = payload if isinstance(payload, list) else [payload]

        lines = [json.dumps(record, ensure_ascii=False, separators=(",", ": ")) for record in records]
        return [
            ParsedDocument(
                text="\n".join(lines),
                metadata={
                    "file_name": file_name,
                    "file_type": self.file_type,
                    "encoding": encoding,
                    "records": len(records),
                },
            )
        ]
