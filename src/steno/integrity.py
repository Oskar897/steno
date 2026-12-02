"""Checksums for downloaded model files.

Direct URL downloads (speaker model, segmentation model) are checked against a pinned SHA-256
before they are put in place; a file that does not match is deleted. Models that come from
Hugging Face go through ``huggingface_hub`` (its own size/etag checks) and are pinned to a
commit instead, see ``steno.asr.PINNED_REVISIONS``.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

log = logging.getLogger(__name__)


class IntegrityError(RuntimeError):
    """A downloaded file does not have the checksum that is pinned for it."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str | None, what: str) -> None:
    """Raise ``IntegrityError`` (and delete ``path``) when its SHA-256 differs from ``expected``.

    ``expected`` None means no checksum is pinned for this file: it is accepted with a warning
    in the log (a model the user chose themselves).
    """
    if not expected:
        log.warning("No pinned checksum for %s: its integrity was not verified", what)
        return
    actual = sha256_file(path)
    if actual != expected.lower():
        Path(path).unlink(missing_ok=True)
        raise IntegrityError(
            f"{what} failed its integrity check (SHA-256 {actual[:12]}... instead of "
            f"{expected[:12]}...); the download was deleted. Try again, or place the file "
            f"manually if it was updated upstream."
        )
    log.info("Checksum of %s verified", what)


if __name__ == "__main__":  # python -m steno.integrity FILE...: print the SHA-256 to pin
    import sys

    for name in sys.argv[1:]:
        print(f"{sha256_file(Path(name))}  {name}")
