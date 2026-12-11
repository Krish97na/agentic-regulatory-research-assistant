from app.services.ingestion_service import ingest_content, list_documents
from app.services.retrieval_service import retrieve


def test_ingest_persists_document_metadata_and_chunks():
    body = b"# A Test Document\n\nDocument ID: TEST-INGEST-001\nVersion: 2.0\n\n## Oversight\n\nHuman supervisors can intervene in a system."
    document_id, chunk_count, added = ingest_content(body, "test_ingest_full.md")
    assert added is True
    assert chunk_count >= 1
    record = next(item for item in list_documents() if item["document_id"] == document_id)
    assert record["source_document_id"] == "TEST-INGEST-001"
    assert record["version"] == "2.0"
    assert len(record["content_hash"]) == 64


def test_duplicate_content_is_not_added_twice():
    body = b"# Duplicate Test\n\n## Section\n\nThis content is unique for duplicate testing."
    first = ingest_content(body, "duplicate_test.md")
    second = ingest_content(body, "duplicate_test.md")
    assert first[0] == second[0]
    assert first[2] is True
    assert second[2] is False


def test_retrieval_returns_traceable_source_passage():
    body = b"# Retrieval Test\n\nDocument ID: RETRIEVAL-001\nVersion: 1.0\n\n## Human Oversight\n\nHuman supervisors must be able to intervene."
    ingest_content(body, "retrieval_test.md")
    results = retrieve("human supervisors intervene", top_k=3)
    assert results
    result = next(item for item in results if item["source_name"] == "retrieval_test.md")
    assert result["source_document_id"] == "RETRIEVAL-001"
    assert result["section"] == "Human Oversight"


def test_docx_ingestion_preserves_heading_context():
    from io import BytesIO
    from docx import Document
    doc = Document()
    doc.add_heading("DOCX Oversight Guide", level=1)
    doc.add_heading("Human Oversight", level=2)
    doc.add_paragraph("Human supervisors should be able to intervene.")
    stream = BytesIO()
    doc.save(stream)
    document_id, chunk_count, added = ingest_content(stream.getvalue(), "oversight_guide.docx")
    assert added is True
    assert chunk_count >= 1
    results = retrieve("human supervisors intervene", top_k=5)
    assert any(item["document_id"] == document_id and "Human Oversight" in item["section"] for item in results)


def test_pdf_ingestion_preserves_page_marker():
    from io import BytesIO
    from reportlab.pdfgen import canvas
    stream = BytesIO()
    pdf = canvas.Canvas(stream)
    pdf.drawString(72, 720, "Human oversight requires supervisors to intervene.")
    pdf.save()
    document_id, chunk_count, added = ingest_content(stream.getvalue(), "oversight.pdf")
    assert added is True
    assert chunk_count >= 1
    results = retrieve("human oversight supervisors intervene", top_k=5)
    result = next(item for item in results if item["document_id"] == document_id)
    assert "Page 1" in result["section"]
