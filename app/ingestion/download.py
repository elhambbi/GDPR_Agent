"""Download the GDPR corpus (not stored in git) from the public EUR-Lex mirror.

Source and licence: data/knowledge_base/gdpr/SOURCE.md. The download is pinned to a commit
so everyone gets identical text, and it is skipped when the corpus is already present."""

import io
import tarfile
import urllib.request

from app.config import KNOWLEDGE_BASE_DIR
from app.logging_utils import logger

MIRROR_COMMIT = "f407c9381a689e64b7ba2576bf274cb07f57babb"
MIRROR_URL = f"https://github.com/xerj-org/corpus-eurlex-core/archive/{MIRROR_COMMIT}.tar.gz"
EXPECTED_FILES = 99 + 173  # articles + recitals


def corpus_present() -> bool:
    return len(list(KNOWLEDGE_BASE_DIR.glob("*/*.txt"))) >= EXPECTED_FILES


def ensure_corpus() -> None:
    if corpus_present():
        return
    logger.info("Downloading the GDPR corpus from %s", MIRROR_URL)
    with urllib.request.urlopen(MIRROR_URL, timeout=60) as response:
        archive = io.BytesIO(response.read())

    prefix = f"corpus-eurlex-core-{MIRROR_COMMIT}/gdpr/"
    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
        for member in tar.getmembers():
            name = member.name.removeprefix(prefix)
            if not member.isfile() or name == member.name or not name.endswith(".txt"):
                continue
            folder = "articles" if name.startswith("art-") else "recitals"
            target = KNOWLEDGE_BASE_DIR / folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())

    if not corpus_present():
        raise RuntimeError(f"Corpus download incomplete: expected {EXPECTED_FILES} files")
