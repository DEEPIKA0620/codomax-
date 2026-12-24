"""Offline smoke/integration tests: real ChromaDB + Gradio, simulated models."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from docx import Document
from pypdf import PdfWriter
from gradio.state_holder import SessionState
import gradio as gr

import app


class FakeEmbedding:
    """Deterministic test vectors; no Hugging Face download or API calls."""
    def encode(self, texts, **kwargs):
        words = ("python", "guido", "salary", "leave", "training", "revenue")
        if isinstance(texts, str):
            texts = [texts]
        vectors = []
        for text in texts:
            vector = np.array([float(word in text.lower()) for word in words] + [0.1])
            vectors.append(vector / np.linalg.norm(vector))
        return np.stack(vectors)


class FakeClient:
    def __init__(self, answer=None, fail=False):
        self.fail = fail
        self.answer = answer
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        if self.fail:
            raise ConnectionError("Simulated provider outage")
        context = kwargs["messages"][-1]["content"]
        answer = self.answer or (
            "Python was created by Guido van Rossum. [Source 1]"
            if "Document context:" in context else "Hello from Elora!"
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])


class EloraTests(unittest.TestCase):
    def setUp(self):
        self.states = []
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.patches = [
            patch.object(app, "embedding_model", FakeEmbedding()),
            patch.object(app, "openrouter_client", FakeClient()),
            patch.object(app, "groq_client", FakeClient()),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for state in self.states:
            app.release_session(state)
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def state(self):
        state = app.create_conversation(app.initialize_app_state())
        self.states.append(state)
        return state

    def file(self, text="Python was created by Guido van Rossum and released in 1991."):
        path = self.folder / "Python_Notes.txt"
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_extraction_formats_and_empty_file(self):
        textfile = self.file()
        self.assertIn("Guido", app.extract_document(textfile)[0]["text"])
        doc = Document()
        doc.add_paragraph("Python was created by Guido van Rossum.")
        docpath = self.folder / "test.docx"
        doc.save(docpath)
        self.assertIn("Guido", app.extract_document(str(docpath))[0]["text"])

        # A readable text PDF, created locally from synthetic test content.
        from pypdf.generic import NameObject, DictionaryObject, DecodedStreamObject
        pdf = PdfWriter()
        page = pdf.add_blank_page(width=600, height=800)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 40 750 Td (Python was created by Guido) Tj ET")
        page[NameObject("/Contents")] = pdf._add_object(stream)
        pdfpath = self.folder / "test.pdf"
        with pdfpath.open("wb") as fp:
            pdf.write(fp)
        self.assertIn("Guido", app.extract_document(str(pdfpath))[0]["text"])
        empty = self.folder / "empty.txt"
        empty.write_text("", encoding="utf-8")
        s = self.state()
        _, results = app.attach_documents_to_chat(s, [str(empty)])
        self.assertEqual(results[0]["status"], "failed")

    def test_rag_and_no_relevant_answer(self):
        s = self.state()
        s, results = app.attach_documents_to_chat(s, [self.file()])
        self.assertEqual(results[0]["status"], "success")
        self.assertEqual(app.detect_automatic_mode(s), "Document Chat")
        self.assertEqual(len(app.get_attachment_details(s)), 1)
        s, result = app.send_elora_message(s, "Who created Python?")
        self.assertIn("Guido", result["answer"])
        self.assertEqual(result["mode"], "Document Chat")
        self.assertTrue(result["sources"])
        self.assertIn("Referenced documents (1)", app.prepare_chat_display(s)[-1]["content"])
        s, result = app.send_elora_message(s, "What is the annual revenue?")
        self.assertIn("couldn't find relevant information", result["answer"])
        self.assertFalse(result["sources"])
        s, result = app.send_elora_message(s, "Summarize the document")
        self.assertEqual(result["intent"], "Document Overview")
        self.assertTrue(result["sources"])

    def test_chat_crud_and_attachment_isolation(self):
        s = self.state()
        first = s["active_chat_id"]
        s, _ = app.attach_documents_to_chat(s, [self.file()])
        document_id = app.get_active_attachments(s)[0]
        s, _ = app.attach_documents_to_chat(s, [self.file()])
        self.assertEqual(len(app.get_active_attachments(s)), 1)
        other = self.state()
        self.assertEqual(app.get_session_collection(other["session"]).count(), 0)
        s = app.create_conversation(s)
        second = s["active_chat_id"]
        self.assertEqual(app.detect_automatic_mode(s), "General Chat")
        s = app.switch_conversation(s, first)
        self.assertEqual(app.get_active_attachments(s), [document_id])
        s = app.rename_conversation(s, first, "Python learning")
        self.assertEqual(app.list_conversations(s, "learning")[0]["chat_id"], first)
        s = app.detach_document_from_chat(s, document_id)
        self.assertEqual(app.detect_automatic_mode(s), "General Chat")
        s = app.delete_conversation(s, first)
        self.assertEqual(s["active_chat_id"], second)

    def test_general_chat_cross_provider_fallback(self):
        s = self.state()
        with patch.object(app, "openrouter_client", FakeClient(fail=True)):
            s, result = app.send_elora_message(s, "Hello Elora!")
        self.assertTrue(result["success"])
        self.assertEqual(result["provider"], "Groq")
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["mode"], "General Chat")
        self.assertEqual(len(app.get_chat_history(s)), 2)

    def test_no_keys_graceful_failure(self):
        s = self.state()
        with patch.object(app, "openrouter_client", None), patch.object(app, "groq_client", None):
            s, result = app.send_elora_message(s, "Hello")
        self.assertFalse(result["success"])
        self.assertIn(".env", result["answer"])

    def test_gradio_events(self):
        async def exercise():
            ui = app.build_elora_ui()
            state = SessionState(ui)
            # Run the Gradio handlers, including the dynamic render callbacks.
            static = {fn.fn.__name__: fn for fn in ui.fns.values() if fn.fn}
            async def call(fn, values):
                return await ui.process_api(fn, values, state=state, session_hash="test-session")
            load = static["load"]
            await call(load, [None])
            ui_id = load.outputs[0]._id
            self.states.append(state[ui_id])
            editor_id = next(c._id for c in ui.blocks.values() if isinstance(c, gr.State) and c._id != ui_id)
            # Gradio constructs renderables as a function called apply.
            renders = [f for f in ui.fns.values() if f.fn and f.fn.__name__ == "apply"]
            self.assertEqual(len(renders), 2)
            chats = next(f for f in renders if len(f.inputs) == 3)
            attachments = next(f for f in renders if len(f.inputs) == 1)

            async def render():
                await call(chats, [None, "", None])
                await call(attachments, [None])

            await render()
            first = state[ui_id]["active_chat_id"]
            send = static["send"]
            await call(send, [None, "Hello Elora!", "GPT OSS 120B"])
            self.assertEqual(len(app.get_chat_history(state[ui_id])), 2)
            await render()

            def by_key(key):
                return next(fn for fn in state.blocks_config.fns.values() if fn.key == key)

            await call(by_key(("rename-event", first)), [])
            self.assertEqual(state[editor_id]["kind"], "rename")
            await render()
            save = by_key(("save-event", first))
            self.assertTrue(save.inputs[1].interactive, "Rename input must be editable")
            await call(save, [None, "Personal test"])
            self.assertEqual(state[ui_id]["chats"][first]["title"], "Personal test")
            await render()
            await call(static["new_chat"], [None])
            second = state[ui_id]["active_chat_id"]
            self.assertNotEqual(first, second)
            await render()
            await call(by_key(("open-event", first)), [None])
            self.assertEqual(state[ui_id]["active_chat_id"], first)
            await render()
            await call(by_key(("delete-event", second)), [])
            await render()
            await call(by_key(("confirm-event", second)), [None])
            self.assertNotIn(second, state[ui_id]["chats"])

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
