"""Upload validation and safe error handling."""
from __future__ import annotations

import pytest

from app import config
from app.services.upload_security import (
    UploadValidationError,
    sanitize_filename,
    validate_upload_content,
)


def upload(client, filename: str, content: bytes, path: str = "/upload/resume"):
    return client.post(
        path,
        files={"file": (filename, content, "application/octet-stream")},
    )


def test_valid_text_upload(client):
    response = upload(client, "resume.txt", b"Jane Doe\nPython developer")
    assert response.status_code == 200
    body = response.json()
    assert "Jane Doe" in body["text"]
    assert body["truncated"] is False


def test_pdf_extension_requires_pdf_content(client):
    response = upload(client, "resume.pdf", b"this is not a pdf")
    assert response.status_code == 400


def test_docx_extension_requires_zip_container(client):
    response = upload(client, "resume.docx", b"PK\x03\x04not a real zip")
    assert response.status_code == 400


def test_docx_with_wrong_zip_contents_rejected(client):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hello.txt", "hello")
    response = upload(client, "resume.docx", buffer.getvalue())
    assert response.status_code == 400


def test_docx_zip_bomb_is_rejected(client, monkeypatch):
    import io
    import zipfile

    monkeypatch.setattr(config, "MAX_DOCX_UNCOMPRESSED_BYTES", 1024)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<doc>" + "a" * 4096 + "</doc>")
    response = upload(client, "resume.docx", buffer.getvalue())
    assert response.status_code == 400
    assert "unsafe" in response.json()["detail"].lower()


def test_unsupported_extension_rejected(client):
    response = upload(client, "resume.exe", b"MZ")
    assert response.status_code == 400


def test_oversized_upload_returns_413(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 16)
    response = upload(client, "resume.txt", b"a" * 64)
    assert response.status_code == 413


def test_empty_upload_rejected(client):
    assert upload(client, "resume.txt", b"").status_code == 400


def test_binary_text_file_rejected(client):
    assert upload(client, "resume.txt", b"abc\x00def").status_code == 400


def test_invalid_utf8_text_rejected(client):
    assert upload(client, "resume.txt", b"\xff\xfe\xfa").status_code == 400


def test_jd_text_endpoint(client):
    ok = client.post("/upload/jd-text", json={"text": "We need a Python engineer."})
    assert ok.status_code == 200
    assert ok.json()["text"] == "We need a Python engineer."
    assert client.post("/upload/jd-text", json={"text": "   "}).status_code == 400


def test_upload_rate_limit_is_enforced(client, monkeypatch):
    from app import rate_limit

    monkeypatch.setattr(config, "RATE_LIMIT_ENABLED", True)
    rate_limit.reset_for_tests()
    # The dependency captured 20/min at import; exhaust the bucket directly.
    for _ in range(20):
        rate_limit.check("upload", "testclient", 20)
    response = upload(client, "resume.txt", b"hello")
    assert response.status_code == 429
    assert response.headers.get("retry-after")


def test_filename_sanitization():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("C:\\Users\\me\\resume.pdf") == "resume.pdf"
    assert sanitize_filename(None) == "upload"
    assert sanitize_filename("resume\x00.pdf") == "resume.pdf"


def test_validate_upload_content_size_cap(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 4)
    with pytest.raises(UploadValidationError):
        validate_upload_content("resume.txt", b"12345")
