"""
Offline unit & API tests for multi-PDF retrieval, /ask validation,
safe_storage_name UUID preservation, collision safety with try/finally,
and blood-group MIN_SCORE abstention.

Run:
    backend/venv312/bin/python -B tests/test_multi_pdf_retrieval.py
"""
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

for k in ("QDRANT_URL", "QDRANT_API_KEY", "GEMINI_API_KEY"):
    os.environ.setdefault(k, "dummy")

# Stub external cloud/model dependencies before importing backend modules,
# mirroring tests/test_guards.py so this suite runs completely offline.
for name in (
    "qdrant_client",
    "qdrant_client.models",
    "sentence_transformers",
    "google",
    "google.genai",
    "google.genai.types",
    "dotenv",
):
    sys.modules.setdefault(name, MagicMock())

sys.modules["google"].genai = sys.modules["google.genai"]
sys.modules["google.genai"].types = sys.modules["google.genai.types"]


class _FakeFieldCondition:
    def __init__(self, key=None, match=None):
        self.key = key
        self.match = match


class _FakeFilter:
    def __init__(self, must=None):
        self.must = must or []


class _FakeMatchValue:
    def __init__(self, value=None):
        self.value = value


class _FakeMatchAny:
    def __init__(self, any=None):
        self.any = any


models_mod = sys.modules["qdrant_client.models"]
models_mod.FieldCondition = _FakeFieldCondition
models_mod.Filter = _FakeFilter
models_mod.MatchValue = _FakeMatchValue
models_mod.MatchAny = _FakeMatchAny
sys.modules["qdrant_client"].models = models_mod

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import llm_provider  # noqa: E402
import main_resolved as api  # noqa: E402
import pdf_processor_resolved as pp  # noqa: E402
import rag_pipeline_integrated as rp  # noqa: E402


def _make_hit(patient_id, doc_id, filename, page, text, score):
    return SimpleNamespace(
        score=score,
        payload={
            "patient_id": patient_id,
            "document_id": doc_id,
            "filename": filename,
            "page": page,
            "text": text,
        },
    )


class _QuotaError(Exception):
    def __init__(self):
        self.code = 429
        self.status = "RESOURCE_EXHAUSTED"
        self.details = {"error": {"details": [{"retryDelay": "3600s"}]}}


class MultiPdfRetrievalTests(unittest.TestCase):
    def test_retrieve_balances_across_multiple_pdfs_and_enforces_ownership(self):
        patient = "patient_multi_001"
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        doc_other = str(uuid.uuid4())

        hits = [
            _make_hit(patient, doc_a, "diabetes.pdf", 1, f"Diabetes chunk {i}", 0.95 - i * 0.02)
            for i in range(6)
        ] + [
            _make_hit(patient, doc_b, "labs.pdf", 1, "HbA1c is 7.2%", 0.70),
            _make_hit(patient, doc_b, "labs.pdf", 2, "Creatinine is 0.9 mg/dL", 0.65),
            # Should be dropped by defense-in-depth checks:
            _make_hit("other_patient", doc_b, "labs.pdf", 1, "Leaked patient B", 0.99),
            _make_hit(patient, doc_other, "unselected.pdf", 1, "Unselected doc", 0.98),
        ]

        mock_qdrant = MagicMock()
        mock_qdrant.query_points.return_value = SimpleNamespace(points=hits)

        with patch.object(rp, "qdrant", mock_qdrant), patch.object(
            rp.embedder, "encode", return_value=MagicMock(tolist=lambda: [0.1, 0.2])
        ):
            selected = rp.retrieve("What are the lab results and diagnosis?", patient, [doc_a, doc_b])

        query_kwargs = mock_qdrant.query_points.call_args.kwargs
        self.assertGreaterEqual(query_kwargs["limit"], rp.TOP_K * 2)
        self.assertEqual(len(selected), rp.TOP_K)
        selected_docs = {h.payload["document_id"] for h in selected}
        self.assertEqual(selected_docs, {doc_a, doc_b})
        self.assertTrue(all(h.payload["patient_id"] == patient for h in selected))

    def test_duplicate_filename_sources_are_preserved_by_document_id(self):
        patient = "patient_dup_001"
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        hits = [
            _make_hit(patient, doc_a, "report.pdf", 1, "Diagnosis: Type 2 diabetes.", 0.85),
            _make_hit(patient, doc_b, "report.pdf", 1, "Medication: Metformin 500 mg.", 0.80),
        ]

        fake_resp = SimpleNamespace(text="Diagnosis is Type 2 diabetes and medication is Metformin 500 mg [Page 1].")
        with patch.object(rp, "retrieve", return_value=hits), patch.object(
            rp, "_generate_with_backoff", return_value=fake_resp
        ):
            res = rp.ask_question("What is the diagnosis and medication?", patient, [doc_a, doc_b])

        self.assertFalse(res["abstained"])
        self.assertEqual(len(res["sources"]), 2)
        self.assertEqual({s["document_id"] for s in res["sources"]}, {doc_a, doc_b})

    def test_demo_fallback_scopes_sources_to_excerpted_documents_and_preserves_multi_source(self):
        patient = "patient_fb_001"
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        doc_c = str(uuid.uuid4())
        doc_d = str(uuid.uuid4())
        hits = [
            _make_hit(patient, doc_a, "report_a.pdf", 1, "Visit 1 HbA1c: 7.8%.", 0.88),
            _make_hit(patient, doc_b, "report_b.pdf", 1, "Visit 2 HbA1c: 7.1%.", 0.84),
            _make_hit(patient, doc_c, "report_c.pdf", 2, "Medications: Metformin 500 mg.", 0.72),
            # 4th document beyond top 3 fallback excerpts should NOT be in fallback sources
            _make_hit(patient, doc_d, "report_d.pdf", 1, "Extra page 1.", 0.55),
        ]

        with patch.object(rp, "retrieve", return_value=hits), patch.object(
            rp, "_generate_with_backoff", side_effect=_QuotaError()
        ):
            res = rp.ask_question("Compare HbA1c across reports", patient, [doc_a, doc_b, doc_c, doc_d])

        self.assertFalse(res["abstained"])
        self.assertTrue(res["demo_fallback"])
        self.assertEqual(res["answer_mode"], "extracted_evidence")
        self.assertEqual(res["mode_code"], "MODE_B")
        self.assertIn("Evidence-Only Fallback", res["answer"])
        self.assertIn("report_a.pdf", res["answer"])
        self.assertIn("report_b.pdf", res["answer"])
        self.assertEqual({s["document_id"] for s in res["sources"]}, {doc_a, doc_b, doc_c})

    def test_ask_endpoint_validation_and_uuid_normalization(self):
        doc_upper = "550E8400-E29B-41D4-A716-446655440000"
        doc_lower = doc_upper.lower()
        doc_second = "660e8400-e29b-41d4-a716-446655440001"

        with patch.object(api, "ensure_collection"), TestClient(api.app) as client:
            # Mixed-case duplicate UUIDs must be rejected
            r_dup = client.post(
                "/ask",
                json={
                    "question": "What is the age?",
                    "patient_id": "patient_001",
                    "document_ids": [doc_upper, doc_lower],
                },
            )
            self.assertEqual(r_dup.status_code, 400)
            self.assertIn("Duplicate", r_dup.json()["detail"])

            # Invalid UUID rejected
            r_bad_doc = client.post(
                "/ask",
                json={
                    "question": "What is the age?",
                    "patient_id": "patient_001",
                    "document_ids": ["not-a-uuid"],
                },
            )
            self.assertEqual(r_bad_doc.status_code, 400)

            # Whitespace-only question rejected
            r_empty = client.post(
                "/ask",
                json={"question": "   \t\n ", "patient_id": "patient_001"},
            )
            self.assertEqual(r_empty.status_code, 400)

            # Valid request normalizes UUIDs to lowercase before calling ask_question
            captured = {}

            def _fake_ask(question, patient_id, document_ids=None):
                captured["question"] = question
                captured["patient_id"] = patient_id
                captured["document_ids"] = document_ids
                return {"answer": "45 [Page 1]", "abstained": False, "sources": []}

            with patch.object(api, "ask_question", side_effect=_fake_ask):
                r_ok = client.post(
                    "/ask",
                    json={
                        "question": "  What is the age?  ",
                        "patient_id": "patient_001",
                        "document_ids": [doc_upper, doc_second],
                    },
                )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(captured["question"], "What is the age?")
            self.assertEqual(captured["document_ids"], [doc_lower, doc_second])

            # Quota error propagates as 429 if raised out of ask_question
            with patch.object(
                api, "ask_question", side_effect=api.GeminiQuotaExceeded("quota")
            ):
                r_429 = client.post(
                    "/ask",
                    json={"question": "Age?", "patient_id": "patient_001"},
                )
            self.assertEqual(r_429.status_code, 429)

    def test_safe_storage_name_preserves_uuid_filenames_and_rejects_control_chars(self):
        bare_uuid = "550e8400-e29b-41d4-a716-446655440000.pdf"
        prefixed_uuid = "report_550e8400-e29b-41d4-a716-446655440000.pdf"
        short_hex = "Patient_1_Abdul218_afff07de48ee.pdf"

        self.assertEqual(api.safe_storage_name(bare_uuid), bare_uuid)
        self.assertEqual(api.safe_storage_name(prefixed_uuid), prefixed_uuid)
        self.assertEqual(api.safe_storage_name(short_hex), short_hex)

        doc_id = "12345678-90ab-cdef-1234-567890abcdef"
        self.assertEqual(
            api.safe_storage_name("plain_report.pdf", document_id=doc_id),
            f"plain_report_{doc_id}.pdf",
        )

        # Plain 12-digit date filename must NOT be mistaken for a UUID suffix
        date_name = api.safe_storage_name("202611061234.pdf", document_id=doc_id)
        self.assertEqual(date_name, f"202611061234_{doc_id}.pdf")

        with self.assertRaises(HTTPException):
            api.clean_original_name("ravi\x00.pdf.pdf")

    def test_collision_handling_and_try_finally_cleanup(self):
        uuid_filename = "550e8400-e29b-41d4-a716-446655440000.pdf"
        tmpdir = tempfile.TemporaryDirectory()
        try:
            upload_dir = Path(tmpdir.name).resolve()

            first_path = api._save_upload_bytes(upload_dir, uuid_filename, b"%PDF-first")
            second_path = api._save_upload_bytes(upload_dir, uuid_filename, b"%PDF-second")

            self.assertEqual(first_path.name, uuid_filename)
            self.assertNotEqual(second_path, first_path)
            self.assertEqual(first_path.read_bytes(), b"%PDF-first")
            self.assertEqual(second_path.read_bytes(), b"%PDF-second")

            # Verify partial file is cleaned up via try/finally if write raises
            fail_name = "partial_cleanup_test.pdf"
            expected_path = upload_dir / api.safe_storage_name(
                fail_name, document_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
            )

            class _FailingWriter:
                def __init__(self, target):
                    with open(target, "wb") as real_handle:
                        real_handle.write(b"partial")

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                def write(self, _data):
                    raise OSError("disk full")

            with patch.object(
                Path,
                "open",
                autospec=True,
                side_effect=lambda self_path, *a, **kw: _FailingWriter(self_path),
            ), self.assertRaises(OSError):
                api._save_upload_bytes(
                    upload_dir,
                    fail_name,
                    b"%PDF-broken",
                    document_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                )
            self.assertFalse(expected_path.exists())
        finally:
            tmpdir.cleanup()

        self.assertFalse(Path(tmpdir.name).exists())

    def test_upload_pdf_collision_via_api_with_try_finally(self):
        uuid_filename = "550e8400-e29b-41d4-a716-446655440000.pdf"
        tmpdir = tempfile.TemporaryDirectory()
        try:
            upload_dir = Path(tmpdir.name).resolve()
            extraction = {
                "pages": [{"page": 1, "text": "Patient: Ravi Kumar Age: 45"}],
                "ocr_used": False,
                "ocr_pages": [],
                "average_ocr_confidence": 0.0,
            }

            with patch.object(api, "UPLOAD_DIR", upload_dir), patch.object(
                api, "SAVE_UPLOADS", True
            ), patch.object(api, "ensure_collection"), patch.object(
                api, "extract_text_from_pdf_bytes", return_value=extraction
            ), patch.object(
                api, "index_pages", return_value={"chunks": 1}
            ), TestClient(api.app) as client:
                r1 = client.post(
                    "/upload-pdf",
                    data={"patient_id": "patient_col_001"},
                    files={"files": (uuid_filename, b"%PDF-1.4\nfirst", "application/pdf")},
                )
                r2 = client.post(
                    "/upload-pdf",
                    data={"patient_id": "patient_col_001"},
                    files={"files": (uuid_filename, b"%PDF-1.4\nsecond", "application/pdf")},
                )

            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            res1 = r1.json()["results"][0]
            res2 = r2.json()["results"][0]
            self.assertEqual(res1["status"], "success")
            self.assertEqual(res2["status"], "success")
            self.assertEqual(res1["storage_filename"], uuid_filename)
            self.assertNotEqual(res2["storage_filename"], res1["storage_filename"])
            self.assertEqual((upload_dir / res1["storage_filename"]).read_bytes(), b"%PDF-1.4\nfirst")
            self.assertEqual((upload_dir / res2["storage_filename"]).read_bytes(), b"%PDF-1.4\nsecond")
        finally:
            tmpdir.cleanup()

    def test_blood_group_queries_abstain_below_min_score_and_on_unrelated_fallback(self):
        patient = "patient_bg_001"
        doc_id = str(uuid.uuid4())
        low_hits = [
            _make_hit(patient, doc_id, "ravi.pdf", 2, "Blood pressure: 150/95 mmHg", rp.MIN_SCORE - 0.01),
            _make_hit(patient, doc_id, "ravi.pdf", 1, "Age: 45 years", None),
        ]

        mock_qdrant = MagicMock()
        mock_qdrant.query_points.return_value = SimpleNamespace(points=low_hits)

        queries = [
            ("What is the patient's blood group?", "English"),
            ("मरीज का ब्लड ग्रुप क्या है?", "Hindi"),
            ("ರೋಗಿಯ ರಕ್ತದ ಗುಂಪು ಯಾವುದು?", "Kannada"),
        ]

        with patch.object(rp, "qdrant", mock_qdrant), patch.object(
            rp.embedder, "encode", return_value=MagicMock(tolist=lambda: [0.1, 0.2])
        ), patch.object(
            rp, "_generate_with_backoff", side_effect=AssertionError("Gemini must not be called below MIN_SCORE")
        ):
            for question, expected_lang in queries:
                res = rp.ask_question(question, patient, [doc_id])
                self.assertTrue(res["abstained"], f"Expected abstention for {question}")
                self.assertEqual(res["language"], expected_lang)
                self.assertEqual(res["sources"], [])

        # Cross-lingual false-positive >= MIN_SCORE on Blood pressure must abstain in BOTH LLM and fallback paths
        false_pos_hits = [
            _make_hit(patient, doc_id, "ravi.pdf", 2, "Blood pressure: 150/95 mmHg", rp.MIN_SCORE + 0.15),
        ]
        with patch.object(rp, "retrieve", return_value=false_pos_hits), patch.object(
            rp, "_generate_with_backoff", side_effect=AssertionError("Entity guard should abstain before LLM")
        ):
            for question, expected_lang in queries:
                res = rp.ask_question(question, patient, [doc_id])
                self.assertTrue(res["abstained"], f"Expected abstention for {question}")
                self.assertEqual(res["mode_code"], "MODE_C")
                self.assertEqual(res["language"], expected_lang)
                self.assertEqual(res["sources"], [])

        # When blood group IS actually in retrieved hits, fallback succeeds
        real_bg_hits = [
            _make_hit(patient, doc_id, "labs.pdf", 1, "Patient blood group: O+ (Rh positive).", 0.75),
        ]
        with patch.object(rp, "retrieve", return_value=real_bg_hits), patch.object(
            rp, "_generate_with_backoff", side_effect=_QuotaError()
        ):
            res = rp.ask_question("What is the patient's blood group?", patient, [doc_id])
            self.assertFalse(res["abstained"])
            self.assertIn("O+", res["answer"])

    def test_outpatient_hba1c_table_regression_page4(self):
        pdf_path = Path(__file__).resolve().parent.parent / "evaluation_pdfs" / "01_general_outpatient_report.pdf"
        if not pdf_path.is_file():
            self.skipTest("evaluation_pdfs/01_general_outpatient_report.pdf not present")

        extraction = pp.extract_text_from_pdf_bytes(pdf_path.read_bytes())
        page4_text = extraction["pages"][3]["text"]
        chunks = rp.chunk_text(page4_text)

        visit1_chunks = [
            c for c in chunks
            if "March 4, 2024" in c and "Hemoglobin A1c" in c and "7.8" in c
        ]
        visit2_chunks = [
            c for c in chunks
            if "June 18, 2024" in c and "Hemoglobin A1c" in c and "7.1" in c
        ]
        self.assertTrue(visit1_chunks, f"Visit 1 HbA1c 7.8% with date missing in chunks: {chunks}")
        self.assertTrue(visit2_chunks, f"Visit 2 HbA1c 7.1% with date missing in chunks: {chunks}")
        self.assertTrue(all(len(c.split()) <= rp.CHUNK_WORDS for c in chunks))

        doc_id = str(uuid.uuid4())
        hits = [
            _make_hit("patient_reg_001", doc_id, "01_general_outpatient_report.pdf", 4, visit1_chunks[0], 0.82),
            _make_hit("patient_reg_001", doc_id, "01_general_outpatient_report.pdf", 4, visit2_chunks[0], 0.80),
        ]
        with patch.object(rp, "retrieve", return_value=hits), patch.object(
            rp, "_generate_with_backoff", side_effect=_QuotaError()
        ):
            res = rp.ask_question("What are the patient's HbA1c values and visit dates?", "patient_reg_001", [doc_id])

        self.assertFalse(res["abstained"])
        self.assertEqual(res["mode_code"], "MODE_B")
        self.assertIn("March 4, 2024", res["answer"])
        self.assertIn("7.8", res["answer"])
        self.assertIn("June 18, 2024", res["answer"])
        self.assertIn("7.1", res["answer"])
        self.assertEqual(len(res["sources"]), 1)
        self.assertIn("7.8", res["sources"][0]["text"])
        self.assertIn("7.1", res["sources"][0]["text"])

    def test_safe_reindex_preserves_old_document_on_verification_failure(self):
        patient = "patient_reidx_001"
        old_doc = str(uuid.uuid4())
        new_doc = str(uuid.uuid4())
        pages = [{"page": 1, "text": "Patient diagnosis: Hypertension"}]

        deleted = []
        with patch.object(rp, "index_pages", return_value={"chunks": 2}), patch.object(
            rp, "_count_document_points", return_value=1
        ), patch.object(
            rp, "delete_document", side_effect=lambda p, d: deleted.append((p, d))
        ):
            with self.assertRaises(RuntimeError):
                rp.reindex_document(patient, old_doc, new_doc, "bp.pdf", pages)

        # Must roll back new_doc ONLY, never old_doc
        self.assertEqual(deleted, [(patient, new_doc)])

        # On successful verification, old_doc is deleted AFTER verification
        deleted.clear()
        with patch.object(rp, "index_pages", return_value={"chunks": 2}), patch.object(
            rp, "_count_document_points", return_value=2
        ), patch.object(
            rp, "delete_document", side_effect=lambda p, d: deleted.append((p, d))
        ):
            out = rp.reindex_document(patient, old_doc, new_doc, "bp.pdf", pages)

        self.assertEqual(out, {"chunks": 2})
        self.assertEqual(deleted, [(patient, old_doc)])

    def test_followup_questions_and_older_vs_newer_comparison(self):
        patient = "patient_follow_001"
        doc_old = str(uuid.uuid4())
        doc_new = str(uuid.uuid4())
        hits = [
            _make_hit(patient, doc_old, "jan_report.pdf", 1, "Jan 2024 HbA1c: 8.4%", 0.80),
            _make_hit(patient, doc_new, "jun_report.pdf", 1, "Jun 2024 HbA1c: 7.1%", 0.85),
        ]

        captured_queries = []

        def _fake_retrieve(q, p, doc_ids=None):
            captured_queries.append(q)
            return hits

        captured_contents = []

        def _fake_gen(contents, language):
            captured_contents.append(contents)
            return SimpleNamespace(text="HbA1c improved from 8.4% in Jan 2024 to 7.1% in Jun 2024 [Page 1].")

        with patch.object(rp, "retrieve", side_effect=_fake_retrieve), patch.object(
            rp, "_generate_with_backoff", side_effect=_fake_gen
        ):
            res = rp.ask_question(
                "How did it change compared to the older report?",
                patient,
                [doc_old, doc_new],
                history=[
                    {"role": "user", "content": "What was the HbA1c in the June report?"},
                    {"role": "assistant", "content": "HbA1c was 7.1% [Page 1]."},
                ],
            )

        self.assertFalse(res["abstained"])
        self.assertEqual(res["mode_code"], "MODE_A")
        self.assertIn("HbA1c", captured_queries[0])
        self.assertIn("<conversation_history>", captured_contents[0])
        self.assertEqual({s["document_id"] for s in res["sources"]}, {doc_old, doc_new})

    def test_gemini_503_and_mode_d_retrieval_error_and_local_llm_provider(self):
        patient = "patient_err_001"
        doc_id = str(uuid.uuid4())
        hits = [_make_hit(patient, doc_id, "labs.pdf", 1, "Hemoglobin: 13.5 g/dL", 0.85)]

        class _ServiceUnavailable503(Exception):
            def __init__(self):
                self.code = 503
                self.status = "UNAVAILABLE"

        with patch.object(rp, "retrieve", return_value=hits), patch.object(
            rp, "gemini"
        ) as mock_gemini, patch.object(rp.time, "sleep"):
            mock_gemini.models.generate_content.side_effect = _ServiceUnavailable503()
            res = rp.ask_question("What is hemoglobin?", patient, [doc_id])
            self.assertFalse(res["abstained"])
            self.assertEqual(res["mode_code"], "MODE_B")
            self.assertTrue(res["demo_fallback"])
            # Ensure AutomaticFunctionCallingConfig(disable=True) is passed when available
            cfg_passed = mock_gemini.models.generate_content.call_args.kwargs["config"]
            self.assertIsNotNone(cfg_passed)

        # MODE D: RetrievalError yields HTTP 503 with mode_code == MODE_D
        mock_qdrant = MagicMock()
        mock_qdrant.query_points.side_effect = ConnectionError("Qdrant unreachable")
        with patch.object(rp, "qdrant", mock_qdrant), patch.object(
            rp.embedder, "encode", return_value=MagicMock(tolist=lambda: [0.1, 0.2])
        ), patch.object(api, "ensure_collection"), TestClient(api.app) as client:
            r_err = client.post(
                "/ask",
                json={"question": "What is hemoglobin?", "patient_id": patient},
            )
            self.assertEqual(r_err.status_code, 503)
            self.assertEqual(r_err.json()["detail"]["mode_code"], "MODE_D")
            self.assertEqual(r_err.json()["detail"]["error_type"], "retrieval_error")

            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertIn("llm", r_health.json())
            self.assertTrue(r_health.json()["llm"]["evidence_only_fallback"])

        # Cross-platform local LLM provider routing (Ollama + llama.cpp + evidence_only)
        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen2.5:3b"},
            clear=False,
        ), patch.object(
            llm_provider,
            "_post_json",
            return_value={"message": {"content": "Hemoglobin is 13.5 g/dL [Page 1]."}},
        ), patch.object(rp, "retrieve", return_value=hits):
            res_ollama = rp.ask_question("What is hemoglobin?", patient, [doc_id])
            self.assertFalse(res_ollama["abstained"])
            self.assertEqual(res_ollama["answer_mode"], "local_llm")
            self.assertEqual(res_ollama["provider"], "ollama")
            self.assertEqual(res_ollama["mode_code"], "MODE_A")

        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "llama_cpp", "LLAMACPP_SERVER_URL": "http://127.0.0.1:8080"},
            clear=False,
        ), patch.object(
            llm_provider,
            "_post_json",
            return_value={
                "model": "med-local.gguf",
                "choices": [{"message": {"content": "Hemoglobin is 13.5 g/dL [Page 1]."}}],
            },
        ), patch.object(rp, "retrieve", return_value=hits):
            res_llama = rp.ask_question("What is hemoglobin?", patient, [doc_id])
            self.assertFalse(res_llama["abstained"])
            self.assertEqual(res_llama["answer_mode"], "local_llm")
            self.assertEqual(res_llama["provider"], "llama_cpp")

        with patch.dict(os.environ, {"LLM_PROVIDER": "evidence_only"}, clear=False), patch.object(
            rp, "retrieve", return_value=hits
        ):
            res_ev = rp.ask_question("What is hemoglobin?", patient, [doc_id])
            self.assertEqual(res_ev["mode_code"], "MODE_B")
            self.assertEqual(res_ev["provider"], "evidence_only")


if __name__ == "__main__":
    unittest.main(verbosity=2)
