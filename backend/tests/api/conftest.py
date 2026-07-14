import glob
import os

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api.deps import get_collection
from app.core.config import settings

# Distinctive name so test vectors can never collide with real documents.
TEST_DOC_NAME = "pytest_api_test_doc.md"
UPLOADS_DIR = settings.upload_path

MD_V1 = b"# Pytest Doc\n\n## Facts\n\nThe pytest test animal is the axolotl.\n"
MD_V2 = b"# Pytest Doc\n\n## Facts\n\nThe pytest test animal is the capybara.\n"


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def collection():
    return get_collection()


@pytest.fixture()
def clean_test_doc(collection):
    """Remove the test document's vectors and upload files after each test."""
    before = set(glob.glob(str(UPLOADS_DIR / "*.md")))
    yield
    got = collection.get(where={"source_name": TEST_DOC_NAME})
    if got["ids"]:
        collection.delete(ids=got["ids"])
    for f in set(glob.glob(str(UPLOADS_DIR / "*.md"))) - before:
        os.remove(f)


def upload(client, content, name=TEST_DOC_NAME):
    return client.post(
        "/api/v1/ingest/",
        files={"file": (name, content, "text/markdown")},
    )
