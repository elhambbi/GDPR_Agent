"""Load the corpus: one Document per article / recital, with citation metadata."""

import re
from pathlib import Path

from langchain_core.documents import Document

_HEADER_RE = re.compile(r"^GDPR — (Article|Recital) (\d+)$")


def parse_file(path: Path) -> Document:
    lines = path.read_text(encoding="utf-8").splitlines()
    match = _HEADER_RE.match(lines[0].strip())
    if not match:
        raise ValueError(f"Unexpected header in {path}: {lines[0]!r}")
    kind, number = match.group(1).lower(), int(match.group(2))

    blank_idx = next((i for i, line in enumerate(lines) if line.strip() == ""), len(lines))
    header_lines = lines[:blank_idx]
    body = "\n".join(lines[blank_idx + 1 :]).strip()

    # Articles carry a title on line 2; recitals don't, so we synthesize one for display.
    title = header_lines[1].strip() if kind == "article" and len(header_lines) > 1 else f"Recital {number}"

    metadata = {
        "doc_id": f"gdpr-{kind}-{number}",
        "doc_type": kind,  # "article" | "recital"
        "number": number,
        "title": title,
        "source": "GDPR (Regulation (EU) 2016/679)",
        "citation": f"GDPR Art. {number}" if kind == "article" else f"GDPR Recital {number}",
    }
    content = f"{title}\n\n{body}" if kind == "article" else body
    return Document(page_content=content, metadata=metadata)


def load_gdpr_corpus(knowledge_base_dir: Path) -> list[Document]:
    documents = []
    for sub in ("articles", "recitals"):
        for path in sorted((knowledge_base_dir / sub).glob("*.txt")):
            documents.append(parse_file(path))
    return documents
