from tests.api.conftest import TEST_DOC_NAME, MD_V1, MD_V2, upload


def test_rejects_non_md(client):
    resp = client.post(
        "/api/v1/ingest/",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Only .md files are allowed"


def test_ingest_stores_blocks_with_metadata(client, collection, clean_test_doc):
    resp = upload(client, MD_V1)
    assert resp.status_code == 200
    body = resp.json()
    assert body["duplicate"] is False
    assert body["fileName"] == TEST_DOC_NAME

    got = collection.get(where={"source_name": TEST_DOC_NAME})
    assert got["ids"], "no blocks stored"
    meta = got["metadatas"][0]
    assert meta["source_name"] == TEST_DOC_NAME
    assert "doc_hash" in meta
    assert "line_start" in meta and "line_end" in meta
    assert "axolotl" in " ".join(got["documents"])


def test_exact_reupload_is_skipped(client, collection, clean_test_doc):
    upload(client, MD_V1)
    n_blocks = len(collection.get(where={"source_name": TEST_DOC_NAME})["ids"])

    resp = upload(client, MD_V1)
    assert resp.status_code == 200
    assert resp.json()["duplicate"] is True
    assert len(collection.get(where={"source_name": TEST_DOC_NAME})["ids"]) == n_blocks


def test_edited_reupload_replaces_old_version(client, collection, clean_test_doc):
    upload(client, MD_V1)
    resp = upload(client, MD_V2)
    assert resp.status_code == 200
    assert resp.json()["duplicate"] is False

    got = collection.get(where={"source_name": TEST_DOC_NAME})
    hashes = {m["doc_hash"] for m in got["metadatas"]}
    docs = " ".join(got["documents"])
    assert len(hashes) == 1, "old version's blocks were not replaced"
    assert "capybara" in docs
    assert "axolotl" not in docs
