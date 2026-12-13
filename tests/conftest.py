import pytest

from groundtruth.config import Settings
from groundtruth.ingest import Chunk
from groundtruth.pipeline import GroundTruth
from groundtruth.retrieve import Index


@pytest.fixture(scope="session")
def engine():
    """The real engine over the built-in corpus (no on-disk cache writes)."""
    return GroundTruth(Settings(), index_dir=None)


def make_chunk(cid, text, title="", sections=(), date="", doc_id=None):
    return Chunk(chunk_id=cid, doc_id=doc_id or cid.split("#")[0], title=title, date=date,
                 sections=tuple(sections), text=text, position=0)


@pytest.fixture
def tiny_index():
    chunks = [make_chunk("a#0", "cat dog"), make_chunk("b#0", "cat cat fish"), make_chunk("c#0", "dog bird")]
    return Index(chunks, Settings())
