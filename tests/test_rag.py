import sys
from collections import deque
from pathlib import Path

from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app
from app import (
    NO_INFORMATION_RESPONSE,
    classify_query,
    format_conversation_history,
    has_sufficient_grounding,
    resolve_follow_up_question,
    rewrite_query,
    route_query,
    update_conversation_history,
)
from hybrid_search import hybrid_search, normalize_semantic_results
from ingest import (
    add_document,
    copy_uploaded_document,
    content_hash,
    delete_document,
    index_uploaded_document,
    update_document,
    validate_uploaded_file,
)
from keyword_search import keyword_search
from utils import create_sample_documents
from evaluation import evaluate_rag
from faithfulness import check_faithfulness


def test_keyword_search_prefers_relevant_chunks() -> None:
    chunks = [
        Document(page_content="Retrieval augmented generation uses embeddings and vector search to answer questions.", metadata={"source": "rag.txt"}),
        Document(page_content="Hybrid search combines semantic and keyword signals for better ranking.", metadata={"source": "hybrid.txt"}),
    ]

    results = keyword_search("What is retrieval augmented generation?", chunks, top_k=1)

    assert results
    assert results[0][0].metadata["source"] == "rag.txt"


def test_create_sample_documents_writes_documents(tmp_path: Path) -> None:
    docs_dir = tmp_path / "documents"
    created_files = create_sample_documents(docs_dir)

    assert created_files
    assert any(path.suffix == ".txt" for path in created_files)


def test_validate_uploaded_file_accepts_supported_types(tmp_path: Path) -> None:
    text_file = tmp_path / "sample.txt"
    text_file.write_text("hello", encoding="utf-8")

    validated_path = validate_uploaded_file(text_file)

    assert validated_path == text_file


def test_copy_uploaded_document_moves_file_into_documents_folder(tmp_path: Path) -> None:
    source_file = tmp_path / "upload.txt"
    source_file.write_text("hello", encoding="utf-8")
    documents_dir = tmp_path / "documents"

    copied_file = copy_uploaded_document(source_file, documents_dir)

    assert copied_file.exists()
    assert copied_file.parent == documents_dir
    assert copied_file.name == source_file.name


def test_index_uploaded_document_works_with_vector_stores_without_persist(tmp_path: Path) -> None:
    source_file = tmp_path / "upload.txt"
    source_file.write_text("The leave policy allows paid vacation days.", encoding="utf-8")
    documents_dir = tmp_path / "documents"

    class StubVectorStore:
        def __init__(self) -> None:
            self.added_documents = []

        def add_documents(self, documents: list[Document]) -> None:
            self.added_documents.extend(documents)

        def get(self, include: list[str] | None = None) -> dict:
            return {"documents": [], "metadatas": []}

    vector_store = StubVectorStore()

    chunk_count, indexed_count = index_uploaded_document(source_file, vector_store, documents_dir)

    assert chunk_count == 1
    assert indexed_count == 1
    assert len(vector_store.added_documents) == 1


def test_classify_query_document_related_questions() -> None:
    assert classify_query("What is RAG?")["category"] == "DOCUMENT_RELATED"
    assert classify_query("What is semantic search?")["category"] == "DOCUMENT_RELATED"
    assert classify_query("What are embeddings?")["category"] == "DOCUMENT_RELATED"


def test_classify_query_follow_up_questions() -> None:
    history = deque([
        ("What is semantic search?", "Semantic search uses vector similarity."),
    ], maxlen=5)
    assert classify_query("How is it different from keyword search?", history)["category"] == "FOLLOW_UP"

    history = deque([
        ("What is semantic search?", "Semantic search uses vector similarity."),
        ("How is it different from keyword search?", "Keyword search uses lexical overlap."),
    ], maxlen=5)
    assert classify_query("Which one uses embeddings?", history)["category"] == "FOLLOW_UP"

    leave_history = deque([
        ("What is the leave policy?", "The leave policy allows paid vacation days."),
    ], maxlen=5)
    assert classify_query("How far in advance should employees request it?", leave_history)["category"] == "FOLLOW_UP"


def test_classify_query_general_or_unrelated_questions() -> None:
    assert classify_query("What is the capital of France?")["category"] == "GENERAL_OR_UNRELATED"
    assert classify_query("Explain quantum computing.")["category"] == "GENERAL_OR_UNRELATED"
    assert classify_query("What is today's weather?")["category"] == "GENERAL_OR_UNRELATED"
    assert classify_query("What is the population of Japan?")["category"] == "GENERAL_OR_UNRELATED"
    assert classify_query("What does RAG say about France?")["category"] == "GENERAL_OR_UNRELATED"
    assert classify_query("Explain the Python programming language.")["category"] == "GENERAL_OR_UNRELATED"


def test_route_query_skips_retrieval_for_general_questions(monkeypatch: object) -> None:
    calls = {"retrieval": 0}

    def fake_retrieve(*_args: object, **_kwargs: object) -> tuple[str, list[object], list[object], list[tuple[Document, float]]]:
        calls["retrieval"] += 1
        return "capital of France", [], [], []

    monkeypatch.setattr(app, "retrieve_context", fake_retrieve)
    result = route_query("What is the capital of France?", deque(maxlen=5), vector_store=object())

    assert result["category"] == "GENERAL_OR_UNRELATED"
    assert result["answer"] == NO_INFORMATION_RESPONSE
    assert calls["retrieval"] == 0


def test_route_query_skips_retrieval_for_unsupported_rag_subject(monkeypatch: object) -> None:
    calls = {"retrieval": 0}

    def fake_retrieve(*_args: object, **_kwargs: object) -> tuple[str, list[object], list[object], list[tuple[Document, float]]]:
        calls["retrieval"] += 1
        return "", [], [], []

    monkeypatch.setattr(app, "retrieve_context", fake_retrieve)
    result = route_query("What does RAG say about France?", deque(maxlen=5), vector_store=object())

    assert result["category"] == "GENERAL_OR_UNRELATED"
    assert result["hybrid_results"] == []
    assert result["answer"] == NO_INFORMATION_RESPONSE
    assert calls["retrieval"] == 0


def test_route_query_uses_history_for_follow_up_and_retrieves_documents(monkeypatch: object) -> None:
    history = deque([
        ("What is semantic search?", "Semantic search uses vector similarity."),
    ], maxlen=5)
    calls = {"retrieval": 0}

    def fake_retrieve(*_args: object, **_kwargs: object) -> tuple[str, list[object], list[object], list[tuple[Document, float]]]:
        calls["retrieval"] += 1
        return "How is semantic search different from keyword search?", [], [], [(Document(page_content="Semantic search uses embeddings.", metadata={"source": "search_methods.txt"}), 0.9)]

    monkeypatch.setattr(app, "retrieve_context", fake_retrieve)
    result = route_query("How is it different from keyword search?", history, vector_store=object())

    assert result["category"] == "FOLLOW_UP"
    assert calls["retrieval"] == 1
    assert result["resolved_question"] == "How is semantic search different from keyword search?"


def test_rewrite_query_expands_known_abbreviation() -> None:
    assert rewrite_query("What is RAG?") == "What is Retrieval-Augmented Generation (RAG)?"
    assert rewrite_query("How work?") == "How does it work?"
    assert rewrite_query("vector db?") == "What is a vector database?"


def test_hybrid_search_deduplicates_and_ranks_results() -> None:
    chunks = [
        Document(page_content="Retrieval augmented generation uses embeddings and vector search to answer questions.", metadata={"source": "rag.txt", "chunk_id": 0}),
        Document(page_content="Hybrid search combines semantic and keyword signals for better ranking.", metadata={"source": "hybrid.txt", "chunk_id": 0}),
        Document(page_content="Vector databases store embeddings for semantic search.", metadata={"source": "vector.txt", "chunk_id": 0}),
    ]

    semantic_results = [
        (chunks[0], 0.20),
        (chunks[1], 0.40),
        (chunks[0], 0.25),
    ]

    hybrid_results = hybrid_search("What is RAG?", chunks, semantic_results, top_k=2)

    assert hybrid_results
    assert len(hybrid_results) == 1
    assert hybrid_results[0][0].metadata["source"] == "rag.txt"


def test_hybrid_search_prefers_rag_document_for_rag_queries() -> None:
    chunks = [
        Document(page_content="Retrieval-Augmented Generation helps language models answer questions using external documents.", metadata={"source": "rag_basics.txt", "chunk_id": 0}),
        Document(page_content="Query rewriting improves retrieval quality for the assistant.", metadata={"source": "query_rewriting_and_ollama.pdf", "chunk_id": 0}),
    ]

    semantic_results = [
        (chunks[0], 0.20),
        (chunks[1], 0.40),
    ]

    hybrid_results = hybrid_search("What is RAG?", chunks, semantic_results, top_k=1)

    assert hybrid_results[0][0].metadata["source"] == "rag_basics.txt"


def test_rewrite_query_leaves_clear_queries_unchanged() -> None:
    assert rewrite_query("How do embeddings improve semantic search?") == "How do embeddings improve semantic search?"
    assert rewrite_query("Who is Elon Musk?") == "Who is Elon Musk?"


def test_keyword_search_does_not_return_duplicate_chunks() -> None:
    chunks = [
        Document(page_content="Embeddings represent text as vectors for semantic search.", metadata={"source": "embeddings.txt", "chunk_id": 0}),
        Document(page_content="Embeddings represent text as vectors for semantic search.", metadata={"source": "embeddings.txt", "chunk_id": 1}),
    ]

    results = keyword_search("embeddings", chunks, top_k=5)

    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == 0


def test_update_conversation_history_keeps_only_latest_five_turns() -> None:
    history = deque(maxlen=5)

    for index in range(6):
        update_conversation_history(history, f"Question {index}", f"Answer {index}")

    assert len(history) == 5
    assert history[0][0] == "Question 1"
    assert history[-1][0] == "Question 5"


def test_format_conversation_history_renders_turns() -> None:
    history = deque(maxlen=5)
    history.append(("What is RAG?", "RAG is retrieval augmented generation."))
    history.append(("How does it work?", "It uses retrieved context to ground responses."))

    formatted = format_conversation_history(history)

    assert "Conversation History:" in formatted
    assert "User: What is RAG?" in formatted
    assert "Assistant: It uses retrieved context to ground responses." in formatted


def test_generate_answer_includes_conversation_history_in_prompt(monkeypatch: object) -> None:
    history = deque(maxlen=5)
    history.append(("What is RAG?", "RAG is retrieval augmented generation."))

    captured: dict[str, str] = {}

    def fake_generate(*args: object, **kwargs: object) -> dict[str, str]:
        captured["prompt"] = kwargs["prompt"]
        return {"response": "A follow-up answer."}

    monkeypatch.setattr(app.ollama, "generate", fake_generate)

    context = [Document(page_content="RAG combines retrieval with generation.", metadata={"source": "rag.txt"})]
    answer = app.generate_answer("How does it work?", context, conversation_history=history)

    assert answer == "A follow-up answer."
    assert "Conversation History (reference resolution only; not factual evidence):" in captured["prompt"]
    assert "User: What is RAG?" in captured["prompt"]
    assert "Question to Answer:\nHow does RAG work?" in captured["prompt"]


def test_hybrid_search_filters_irrelevant_documents_for_semantic_search_queries() -> None:
    relevant_chunk = Document(
        page_content="Semantic search uses vector similarity to find conceptually related passages.",
        metadata={"source": "search_methods.txt", "chunk_id": 0},
    )
    irrelevant_chunk = Document(
        page_content="The leave policy allows paid vacation days and requires advance notice.",
        metadata={"source": "upload_test.txt", "chunk_id": 0},
    )
    chunks = [relevant_chunk, irrelevant_chunk]
    # Raw Chroma distances: lower means a closer semantic match.
    semantic_results = [(relevant_chunk, 0.21), (irrelevant_chunk, 1.25)]

    hybrid_results = hybrid_search("How is it different from keyword search?", chunks, semantic_results, top_k=4)

    assert hybrid_results
    assert hybrid_results[0][0].metadata["source"] == "search_methods.txt"
    assert all(result[0].metadata["source"] != "upload_test.txt" for result in hybrid_results)


def test_generate_answer_prompt_anchors_on_the_current_question() -> None:
    context = [Document(page_content="Semantic search uses vector similarity while keyword search uses lexical overlap.", metadata={"source": "search_methods.txt"})]

    captured: dict[str, str] = {}

    def fake_generate(*args: object, **kwargs: object) -> dict[str, str]:
        captured["prompt"] = kwargs["prompt"]
        return {"response": "Semantic search ranks by meaning."}

    app.ollama.generate = fake_generate

    answer = app.generate_answer("How is semantic search different from keyword search?", context)

    assert answer == "Semantic search ranks by meaning."
    assert "Answer the Question to Answer" in captured["prompt"]
    assert "Retrieved Context:" in captured["prompt"]
    assert "Question to Answer:" in captured["prompt"]


def test_resolve_follow_up_question_identifies_compared_search_methods() -> None:
    history = deque(maxlen=5)
    history.append(("What is semantic search?", "Semantic search uses vector similarity."))
    history.append(("How is it different from keyword search?", "Keyword search uses lexical overlap."))

    resolved = resolve_follow_up_question("Which one uses embeddings?", history)

    assert resolved == "Which of semantic search and keyword search uses embeddings?"


def test_resolve_follow_up_question_preserves_other_reference_cases() -> None:
    leave_history = deque([("What is the leave policy?", "It allows paid vacation days.")], maxlen=5)
    rag_history = deque([("What is RAG?", "RAG uses external documents.")], maxlen=5)

    assert resolve_follow_up_question("How far in advance should employees request it?", leave_history) == "How far in advance should employees request the leave policy?"
    assert resolve_follow_up_question("How does it use external documents?", rag_history) == "How does RAG use external documents?"


def test_generate_answer_uses_resolved_question_only_for_reference_resolution(monkeypatch: object) -> None:
    history = deque([
        ("What is semantic search?", "Semantic search uses vector similarity."),
        ("How is it different from keyword search?", "Keyword search uses lexical overlap."),
    ], maxlen=5)
    context = [
        Document(page_content="Embeddings convert text into vectors. ChromaDB stores embeddings.", metadata={"source": "embeddings_and_chroma.txt"}),
        Document(page_content="Semantic search uses vector similarity. Keyword search uses lexical overlap.", metadata={"source": "search_methods.txt"}),
    ]
    captured: dict[str, str] = {}

    def fake_generate(*_args: object, **kwargs: object) -> dict[str, str]:
        captured["prompt"] = kwargs["prompt"]
        return {"response": "Semantic search uses embeddings."}

    monkeypatch.setattr(app.ollama, "generate", fake_generate)
    answer = app.generate_answer("Which one uses embeddings?", context, conversation_history=history)

    assert answer == "Semantic search uses embeddings."
    assert "Question to Answer:" in captured["prompt"]
    assert "Which of semantic search and keyword search uses embeddings?" in captured["prompt"]
    assert "not an unrelated term in Retrieved Context" in captured["prompt"]


def test_grounding_check_rejects_empty_and_irrelevant_context() -> None:
    rag_context = [Document(page_content="RAG uses retrieval from external documents.", metadata={"source": "rag.txt"})]

    assert not has_sufficient_grounding("What is the capital of France?", [])
    assert not has_sufficient_grounding("What is the population of Japan?", rag_context)


def test_grounding_check_rejects_keyword_neighbour_when_named_fact_is_missing() -> None:
    rag_context = [Document(page_content="RAG retrieves relevant chunks from a document store.", metadata={"source": "rag.txt"})]

    assert not has_sufficient_grounding("What does RAG say about France?", rag_context)


def test_generate_answer_rejects_unsupported_context_without_calling_ollama(monkeypatch: object) -> None:
    history = deque([("What is semantic search?", "Semantic search uses vector similarity.")], maxlen=5)
    context = [Document(page_content="Semantic search uses vector similarity.", metadata={"source": "search_methods.txt"})]

    def fail_if_called(*_args: object, **_kwargs: object) -> dict[str, str]:
        raise AssertionError("Ollama must not be called for insufficient context")

    monkeypatch.setattr(app.ollama, "generate", fail_if_called)

    assert app.generate_answer("What is the population of Japan?", context, conversation_history=history) == NO_INFORMATION_RESPONSE


def test_normalize_semantic_results_converts_lower_distance_to_higher_similarity() -> None:
    close = Document(page_content="close", metadata={"source": "close.txt"})
    far = Document(page_content="far", metadata={"source": "far.txt"})

    results = normalize_semantic_results([(far, 1.5), (close, 0.2)])

    assert results[0][0] == close
    assert 0 < results[0][1] <= 1


def test_hybrid_search_removes_duplicate_chunks() -> None:
    chunk = Document(page_content="Semantic search uses vector similarity.", metadata={"source": "methods.txt", "chunk_id": 0})
    results = hybrid_search("semantic search", [chunk], [(chunk, 0.2), (chunk, 0.4)], top_k=4)

    assert len(results) == 1


def test_display_sources_only_lists_the_chunks_given_to_answer_generation(capsys: object) -> None:
    relevant = Document(page_content="Semantic search uses vector similarity.", metadata={"source": "search_methods.txt"})

    app.display_sources([relevant])

    output = capsys.readouterr().out
    assert "search_methods.txt" in output
    assert "upload_test.txt" not in output


def test_evaluation_dataset_loads_with_required_fields() -> None:
    cases = evaluate_rag.load_evaluation_cases()

    assert len(cases) >= 27
    assert {case["type"] for case in cases} >= {"direct", "follow_up", "no_relevant_information"}
    assert all(
        (case["type"] in {"classification", "classification_followup"} and "expected_category" in case)
        or (case["type"] in {"direct", "follow_up", "no_relevant_information"} and evaluate_rag.REQUIRED_FIELDS <= set(case))
        for case in cases
    )


def test_evaluation_direct_case_checks_source_and_answer(monkeypatch: object) -> None:
    document = Document(page_content="RAG uses retrieval and external documents.", metadata={"source": "rag_basics.txt"})
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("What is RAG?", [], [], [(document, 0.9)]))
    monkeypatch.setattr(app, "generate_answer", lambda *_args, **_kwargs: "RAG uses retrieval and external documents.")
    case = {"id": "direct", "type": "direct", "question": "What is RAG?", "expected_source": "rag_basics.txt", "expected_answer_keywords": ["retrieval", "external documents"], "expected_behavior": "answer_from_documents"}

    result = evaluate_rag.evaluate_case(object(), case)

    assert result["passed"]
    assert result["checks"] == {"source": True, "answer": True}


def test_evaluation_follow_up_replays_history(monkeypatch: object) -> None:
    document = Document(page_content="Semantic search uses vectors; keyword search uses lexical overlap.", metadata={"source": "search_methods.txt"})
    asked: list[tuple[str, int]] = []

    def fake_retrieve(_store: object, question: str, **_kwargs: object) -> tuple[str, list[object], list[object], list[tuple[Document, float]]]:
        asked.append((question, 0))
        return question, [], [], [(document, 0.9)]

    def fake_answer(question: str, _context: list[Document], conversation_history: object = None) -> str:
        asked[-1] = (question, len(conversation_history))
        return "Semantic search uses vectors while keyword search uses lexical overlap."

    monkeypatch.setattr(app, "retrieve_context", fake_retrieve)
    monkeypatch.setattr(app, "generate_answer", fake_answer)
    case = {"id": "follow", "type": "follow_up", "question": "How is it different?", "history": ["What is semantic search?"], "expected_source": "search_methods.txt", "expected_answer_keywords": ["semantic", "lexical"], "expected_behavior": "answer_from_documents"}

    result = evaluate_rag.evaluate_case(object(), case)

    assert result["passed"]
    assert asked == [("What is semantic search?", 0), ("How is it different?", 1)]


def test_evaluation_no_information_requires_empty_sources_and_fallback(monkeypatch: object) -> None:
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("capital of France", [], [], []))
    monkeypatch.setattr(app, "generate_answer", lambda *_args, **_kwargs: "I could not find that information in the provided documents.")
    case = {"id": "none", "type": "no_relevant_information", "question": "What is the capital of France?", "expected_source": None, "expected_answer_keywords": [], "expected_behavior": "should_not_answer_from_documents"}

    result = evaluate_rag.evaluate_case(object(), case)

    assert result["passed"]


def test_evaluation_summary_counts_passes_and_failures() -> None:
    summary = evaluate_rag.build_summary([
        {"type": "direct", "passed": True},
        {"type": "direct", "passed": False},
        {"type": "follow_up", "passed": True},
        {"type": "no_relevant_information", "passed": True},
    ])

    assert summary["total"] == 4
    assert summary["passed"] == 3
    assert summary["by_type"]["direct"] == {"passed": 1, "total": 2}


def test_evaluation_normalizes_full_path_sources_and_matches_any_rank(monkeypatch: object) -> None:
    first = Document(page_content="Embeddings use vectors.", metadata={"source": "C:\\RAG_ASSISTANT\\documents\\embeddings_and_chroma.txt"})
    expected = Document(page_content="Semantic search uses vector similarity.", metadata={"source": "C:\\RAG_ASSISTANT\\documents\\search_methods.txt"})
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("semantic", [], [], [(first, 0.9), (expected, 0.8)]))
    monkeypatch.setattr(app, "generate_answer", lambda *_args, **_kwargs: "Semantic search uses vector similarity.")
    case = {"id": "path", "type": "direct", "question": "What is semantic search?", "expected_source": "search_methods.txt", "expected_answer_keywords": ["vector similarity"], "expected_behavior": "answer_from_documents"}

    result = evaluate_rag.evaluate_case(object(), case)

    assert result["passed"]
    assert result["retrieved_sources"] == ["embeddings_and_chroma.txt", "search_methods.txt"]


def test_evaluation_keyword_matching_is_case_and_whitespace_insensitive() -> None:
    answer = "Embeddings are VECTORS that capture the\n semantic   meaning of text."

    assert evaluate_rag.keyword_coverage(answer, [["vectors", "vector"], "semantic meaning"])


def test_evaluation_direct_embeddings_accepts_text_representation_wording() -> None:
    answer = "Embeddings are text representations that capture semantic meaning, allowing systems to find related content even when the wording differs."

    assert evaluate_rag.keyword_coverage(
        answer,
        [["vectors", "vector", "text representations", "numerical representations"], ["semantic meaning", "meaning of text"]],
    )


def test_evaluation_accepts_document_store_as_direct_rag_evidence() -> None:
    answer = "RAG retrieves relevant chunks from a document store before answering."

    assert evaluate_rag.keyword_coverage(answer, [["external documents", "document store", "documents"]])


def test_evaluation_follow_up_matches_normalized_source(monkeypatch: object) -> None:
    document = Document(page_content="Semantic search uses embeddings.", metadata={"source": "C:\\docs\\search_methods.txt"})
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("semantic", [], [], [(document, 0.9)]))
    monkeypatch.setattr(app, "generate_answer", lambda *_args, **_kwargs: "Semantic search uses embeddings.")
    case = {"id": "follow-path", "type": "follow_up", "question": "Which one uses embeddings?", "history": ["What is semantic search?"], "expected_source": "search_methods.txt", "expected_answer_keywords": ["semantic", "embeddings"], "expected_behavior": "answer_from_documents"}

    assert evaluate_rag.evaluate_case(object(), case)["passed"]


# ---------------------------------------------------------------------------
# Retrieval-quality changes: sentence-aligned chunking, BM25 keyword scoring,
# stricter hybrid gate, and back-reference context expansion.
# ---------------------------------------------------------------------------
from hybrid_search import expand_with_context  # noqa: E402
from ingest import chunk_text, split_documents  # noqa: E402


def test_chunk_text_splits_concepts_and_keeps_back_references_together() -> None:
    text = (
        "\ufeffEmbeddings convert text into vectors that capture semantic meaning.\n"
        "These vectors allow systems to find related content even when the wording differs.\n"
        "ChromaDB is a vector database that stores embeddings."
    )

    chunks = chunk_text(text)

    assert chunks == [
        "Embeddings convert text into vectors that capture semantic meaning. These vectors allow systems to find related content even when the wording differs.",
        "ChromaDB is a vector database that stores embeddings.",
    ]


def test_split_documents_records_position_within_each_source() -> None:
    documents = [
        Document(page_content="Semantic search uses vector similarity between passages. Keyword search uses lexical overlap between words.", metadata={"source": "a.txt"}),
        Document(page_content="The leave policy allows paid vacation days.", metadata={"source": "b.txt"}),
    ]

    chunks = split_documents(documents)

    assert [(c.metadata["source"], c.metadata["chunk_index"]) for c in chunks] == [("a.txt", 0), ("a.txt", 1), ("b.txt", 0)]
    assert [c.metadata["chunk_id"] for c in chunks] == [0, 1, 2]


def test_keyword_search_ignores_stop_word_overlap() -> None:
    chunks = [
        Document(page_content="The system retrieves chunks and passes them to the model.", metadata={"source": "rag.txt"}),
        Document(page_content="Keyword search uses lexical overlap.", metadata={"source": "search.txt"}),
    ]

    results = keyword_search("semantic and keyword search", chunks, top_k=4)

    assert [doc.metadata["source"] for doc, _ in results] == ["search.txt"]


def test_hybrid_search_drops_chunk_that_only_shares_a_generic_word() -> None:
    rag = Document(page_content="Retrieval-Augmented Generation, or RAG, helps language models answer questions.", metadata={"source": "rag_basics.txt", "chunk_index": 0})
    pdf = Document(page_content="Query rewriting improves retrieval.", metadata={"source": "query_rewriting_and_ollama.pdf", "chunk_index": 0})
    # Distances measured with all-MiniLM-L6-v2 for the rewritten "What is RAG?" query.
    semantic_results = [(rag, 0.707), (pdf, 1.347)]

    results = hybrid_search("What is Retrieval-Augmented Generation (RAG)?", [rag, pdf], semantic_results, top_k=4)

    assert [doc.metadata["source"] for doc, _ in results] == ["rag_basics.txt"]


def test_hybrid_search_rescues_rare_exact_term_when_embeddings_are_unsure() -> None:
    keyword = Document(page_content="Keyword search uses term statistics such as TF-IDF or BM25.", metadata={"source": "search_methods.txt", "chunk_index": 1})
    other = Document(page_content="Embeddings convert text into vectors.", metadata={"source": "embeddings.txt", "chunk_index": 0})
    # Both below the semantic floor (similarity < 0.5): only lexical evidence can decide.
    semantic_results = [(other, 1.35), (keyword, 1.40)]

    results = hybrid_search("What is BM25?", [keyword, other], semantic_results, top_k=4)

    assert [doc.metadata["source"] for doc, _ in results] == ["search_methods.txt"]


def test_expand_with_context_adds_referenced_sentences_in_document_order() -> None:
    chunks = [
        Document(page_content="Semantic search uses vector similarity.", metadata={"source": "search_methods.txt", "chunk_index": 0}),
        Document(page_content="Keyword search uses lexical overlap.", metadata={"source": "search_methods.txt", "chunk_index": 1}),
        Document(page_content="Hybrid search combines both approaches.", metadata={"source": "search_methods.txt", "chunk_index": 2}),
    ]

    expanded = expand_with_context([(chunks[2], 0.8)], chunks)

    assert len(expanded) == 1
    assert expanded[0][0].page_content == "Semantic search uses vector similarity. Keyword search uses lexical overlap. Hybrid search combines both approaches."
    assert expanded[0][1] == 0.8


def test_expand_with_context_leaves_self_contained_chunks_alone() -> None:
    chunks = [
        Document(page_content="Semantic search uses vector similarity.", metadata={"source": "search_methods.txt", "chunk_index": 0}),
        Document(page_content="Keyword search uses lexical overlap.", metadata={"source": "search_methods.txt", "chunk_index": 1}),
    ]

    expanded = expand_with_context([(chunks[1], 0.7)], chunks)

    assert [doc.page_content for doc, _ in expanded] == ["Keyword search uses lexical overlap."]


def test_index_uploaded_document_replaces_existing_chunks_of_same_file(tmp_path: Path) -> None:
    source_file = tmp_path / "upload.txt"
    source_file.write_text("The leave policy allows paid vacation days.", encoding="utf-8")
    documents_dir = tmp_path / "documents"

    class StubVectorStore:
        def __init__(self) -> None:
            self.rows = {"upload.txt::0": Document(page_content="old text", metadata={"source": "upload.txt"})}

        def get(self, include: list[str] | None = None, where: dict | None = None) -> dict:
            rows = {
                key: value
                for key, value in self.rows.items()
                if not where or all(value.metadata.get(field) == expected for field, expected in where.items())
            }
            return {"ids": list(rows), "documents": [d.page_content for d in rows.values()], "metadatas": [d.metadata for d in rows.values()]}

        def delete(self, ids: list[str]) -> None:
            for key in ids:
                self.rows.pop(key, None)

        def add_documents(self, documents: list[Document], ids: list[str]) -> None:
            self.rows.update(dict(zip(ids, documents)))

    store = StubVectorStore()
    index_uploaded_document(source_file, store, documents_dir)
    index_uploaded_document(source_file, store, documents_dir)

    assert [d.page_content for d in store.rows.values()] == ["The leave policy allows paid vacation days."]


class InMemoryVectorStore:
    """Small vector-store test double that keeps per-ID embedding snapshots."""

    def __init__(self) -> None:
        self.rows: dict[str, Document] = {}
        self.embeddings: dict[str, str] = {}
        self.embedding_calls = 0

    def get(self, include: list[str] | None = None, where: dict | None = None) -> dict:
        selected = [
            (chunk_id, document)
            for chunk_id, document in self.rows.items()
            if not where or all(document.metadata.get(key) == value for key, value in where.items())
        ]
        result = {
            "ids": [chunk_id for chunk_id, _ in selected],
            "metadatas": [document.metadata for _, document in selected],
        }
        if not include or "documents" in include:
            result["documents"] = [document.page_content for _, document in selected]
        return result

    def delete(self, ids: list[str]) -> None:
        for chunk_id in ids:
            self.rows.pop(chunk_id, None)
            self.embeddings.pop(chunk_id, None)

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        for chunk_id, document in zip(ids, documents):
            self.rows[chunk_id] = document
            self.embeddings[chunk_id] = f"embedded:{document.page_content}"
            self.embedding_calls += 1


def test_add_document_indexes_chunks_and_content_hash(tmp_path: Path) -> None:
    source_file = tmp_path / "guide.txt"
    source_file.write_text(
        "The first document sentence describes the service and its main purpose. "
        "The second document sentence explains how users access the service.",
        encoding="utf-8",
    )
    store = InMemoryVectorStore()
    documents_dir = tmp_path / "documents"

    result = add_document(source_file, store, documents_dir)

    assert result.status == "added"
    assert result.chunks_created == 2
    assert len(store.rows) == 2
    assert all(len(document.metadata["content_hash"]) == 64 for document in store.rows.values())


def test_duplicate_document_with_different_filename_is_not_reindexed(tmp_path: Path) -> None:
    first_file = tmp_path / "original.txt"
    duplicate_file = tmp_path / "renamed.txt"
    content = "The same exact content should only be indexed once in the vector database."
    first_file.write_text(content, encoding="utf-8")
    duplicate_file.write_text(content, encoding="utf-8")
    store = InMemoryVectorStore()
    documents_dir = tmp_path / "documents"

    first_result = add_document(first_file, store, documents_dir)
    original_rows = dict(store.rows)
    original_embeddings = dict(store.embeddings)
    original_embedding_calls = store.embedding_calls
    duplicate_result = add_document(duplicate_file, store, documents_dir)

    assert first_result.status == "added"
    assert duplicate_result.status == "duplicate"
    assert duplicate_result.duplicate_source == "original.txt"
    assert store.rows == original_rows
    assert store.embeddings == original_embeddings
    assert store.embedding_calls == original_embedding_calls
    assert not (documents_dir / "renamed.txt").exists()


def test_duplicate_detection_backfills_hash_for_legacy_indexed_source(tmp_path: Path) -> None:
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    content = "This existing indexed document predates content hash metadata."
    (documents_dir / "legacy.txt").write_text(content, encoding="utf-8")
    upload_file = tmp_path / "another-name.txt"
    upload_file.write_text(content, encoding="utf-8")
    store = InMemoryVectorStore()
    store.rows["legacy.txt::0"] = Document(page_content=content, metadata={"source": "legacy.txt"})
    store.embeddings["legacy.txt::0"] = "original legacy embedding"

    result = add_document(upload_file, store, documents_dir)

    assert result.status == "duplicate"
    assert result.duplicate_source == "legacy.txt"
    assert store.embedding_calls == 0
    assert list(store.rows) == ["legacy.txt::0"]


def test_update_replaces_only_the_named_sources_chunks(tmp_path: Path) -> None:
    source_file = tmp_path / "policy.txt"
    source_file.write_text(
        "The old policy grants fourteen annual leave days. "
        "Employees submit old policy requests through a manager.",
        encoding="utf-8",
    )
    unrelated_file = tmp_path / "unrelated.txt"
    unrelated_file.write_text("The unrelated record describes the office parking schedule.", encoding="utf-8")
    store = InMemoryVectorStore()
    documents_dir = tmp_path / "documents"
    add_document(unrelated_file, store, documents_dir)
    add_document(source_file, store, documents_dir)
    unrelated_ids = {chunk_id for chunk_id, doc in store.rows.items() if doc.metadata["source"] == "unrelated.txt"}
    unrelated_embeddings = {chunk_id: store.embeddings[chunk_id] for chunk_id in unrelated_ids}
    old_chunk_count = len([doc for doc in store.rows.values() if doc.metadata["source"] == "policy.txt"])

    source_file.write_text(
        "The new policy grants twenty annual leave days. "
        "Employees submit updated requests through the new portal. "
        "Managers review each request before approval.",
        encoding="utf-8",
    )
    result = update_document(source_file, store, documents_dir)
    policy_documents = [doc for doc in store.rows.values() if doc.metadata["source"] == "policy.txt"]

    assert result.status == "updated"
    assert result.chunks_created == 3
    assert len(policy_documents) == 3
    assert len(store.rows) == len(unrelated_ids) + 3
    assert all("old policy" not in doc.page_content.lower() for doc in policy_documents)
    assert any("twenty annual leave days" in doc.page_content for doc in policy_documents)
    assert all(doc.metadata["content_hash"] == content_hash(source_file) for doc in policy_documents)
    assert {chunk_id: store.embeddings[chunk_id] for chunk_id in unrelated_ids} == unrelated_embeddings
    assert old_chunk_count == 2


def test_delete_removes_only_source_chunks_and_missing_source_is_noop(tmp_path: Path) -> None:
    documents_dir = tmp_path / "documents"
    store = InMemoryVectorStore()
    first_file = tmp_path / "remove.txt"
    first_file.write_text(
        "This first sentence belongs to the source that should be removed. "
        "Managers review the source document before it can be removed.",
        encoding="utf-8",
    )
    other_file = tmp_path / "keep.txt"
    other_file.write_text("This separate document must remain indexed after deletion.", encoding="utf-8")
    add_document(first_file, store, documents_dir)
    add_document(other_file, store, documents_dir)
    other_rows = {
        chunk_id: document
        for chunk_id, document in store.rows.items()
        if document.metadata["source"] == "keep.txt"
    }
    other_embeddings = {chunk_id: store.embeddings[chunk_id] for chunk_id in other_rows}

    assert delete_document("remove.txt", store, documents_dir) == 2
    assert not any(doc.metadata["source"] == "remove.txt" for doc in store.rows.values())
    assert store.rows == other_rows
    assert store.embeddings == other_embeddings
    assert not (documents_dir / "remove.txt").exists()
    assert delete_document("missing.txt", store, documents_dir) == 0


def test_add_update_delete_preserve_unrelated_chunk_ids_and_embeddings(tmp_path: Path) -> None:
    store = InMemoryVectorStore()
    documents_dir = tmp_path / "documents"
    stable_file = tmp_path / "stable.txt"
    stable_file.write_text("This stable source must never be re-embedded during other operations.", encoding="utf-8")
    add_document(stable_file, store, documents_dir)
    stable_ids = {chunk_id for chunk_id, doc in store.rows.items() if doc.metadata["source"] == "stable.txt"}
    stable_embeddings = {chunk_id: store.embeddings[chunk_id] for chunk_id in stable_ids}

    managed_file = tmp_path / "managed.txt"
    managed_file.write_text("This document is added independently of the stable source.", encoding="utf-8")
    add_document(managed_file, store, documents_dir)
    managed_file.write_text("This updated version replaces only the managed source document.", encoding="utf-8")
    update_document(managed_file, store, documents_dir)
    delete_document("managed.txt", store, documents_dir)

    assert stable_ids <= store.rows.keys()
    assert {chunk_id: store.embeddings[chunk_id] for chunk_id in stable_ids} == stable_embeddings


# ---------------------------------------------------------------------------
# Cross-encoder reranking (second retrieval stage).  A fake model stands in for
# ms-marco-MiniLM so these tests run without downloading anything.
# ---------------------------------------------------------------------------
import reranker as reranker_module  # noqa: E402
from reranker import CrossEncoderReranker  # noqa: E402


class FakeCrossEncoder:
    """Scores a pair by a lookup on the chunk text; unknown chunks are clearly irrelevant."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls = 0

    def predict(self, pairs, show_progress_bar: bool = False):
        self.calls += 1
        return [self.scores.get(text, -11.0) for _query, text in pairs]


def _doc(text: str, source: str = "search_methods.txt", index: int = 0) -> Document:
    return Document(page_content=text, metadata={"source": source, "chunk_index": index})


def test_reranker_reorders_by_cross_encoder_score_and_records_scores() -> None:
    semantic = _doc("Semantic search uses vector similarity.", index=0)
    keyword = _doc("Keyword search uses BM25.", index=1)
    model = FakeCrossEncoder({semantic.page_content: 1.0, keyword.page_content: 6.0})

    results = CrossEncoderReranker(model).rerank("What is BM25?", [(semantic, 0.9), (keyword, 0.6)])

    assert [doc.page_content for doc, _ in results] == [keyword.page_content, semantic.page_content]
    assert results[0][0].metadata["rerank_score"] == 6.0
    assert results[0][0].metadata["first_stage_score"] == 0.6
    assert 0.99 < results[0][1] <= 1.0  # sigmoid of the logit


def test_reranker_drops_candidates_below_minimum_score() -> None:
    relevant = _doc("RAG retrieves documents.", source="rag_basics.txt")
    unrelated = _doc("Retrieval-Augmented Generation helps language models.", source="rag_basics.txt", index=1)
    model = FakeCrossEncoder({relevant.page_content: 3.0, unrelated.page_content: -10.7})

    results = CrossEncoderReranker(model, min_score=-6.0).rerank("Explain Python.", [(unrelated, 0.6), (relevant, 0.5)])

    assert [doc.page_content for doc, _ in results] == [relevant.page_content]


def test_reranker_keeps_only_top_k_and_handles_empty_input() -> None:
    docs = [_doc(f"chunk {i}", index=i) for i in range(5)]
    model = FakeCrossEncoder({doc.page_content: float(i) for i, doc in enumerate(docs)})
    reranker = CrossEncoderReranker(model)

    results = reranker.rerank("q", [(doc, 0.5) for doc in docs], top_k=2)

    assert [doc.page_content for doc, _ in results] == ["chunk 4", "chunk 3"]
    assert reranker.rerank("q", []) == []


def test_get_reranker_falls_back_to_none_when_model_cannot_load(monkeypatch: object) -> None:
    import sentence_transformers

    def broken(*_args: object, **_kwargs: object) -> None:
        raise OSError("no network")

    monkeypatch.setattr(reranker_module, "_reranker", None)
    monkeypatch.setattr(reranker_module, "_load_failed", False)
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", broken)

    assert reranker_module.get_reranker(force=True) is None
    assert reranker_module.get_reranker(force=True) is None  # does not retry every query


def test_get_reranker_respects_disable_switch(monkeypatch: object) -> None:
    monkeypatch.setattr(reranker_module, "ENABLE_RERANKING", False)
    monkeypatch.setattr(reranker_module, "_load_failed", False)
    sentinel = CrossEncoderReranker(FakeCrossEncoder({}))
    monkeypatch.setattr(reranker_module, "_reranker", sentinel)

    assert reranker_module.get_reranker() is None
    assert reranker_module.get_reranker(force=True) is sentinel


class FakeFaithfulnessEmbeddings:
    """Deterministic embeddings for testing verdict aggregation without model loading."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        grounded = [1.0, 0.0, 0.0]
        unrelated = [0.0, 1.0, 0.0]
        return [
            unrelated if "Eiffel Tower" in text or "qubits" in text else grounded
            for text in texts
        ]


def test_faithfulness_marks_document_supported_answer() -> None:
    context = "Semantic search uses vector similarity to find conceptually related passages."
    result = check_faithfulness(context, [context], FakeFaithfulnessEmbeddings())

    assert result.verdict == "SUPPORTED"
    assert len(result.sentences) == 1
    assert result.sentences[0].verdict == "SUPPORTED"


def test_faithfulness_marks_mixed_grounded_and_unrelated_answer_partial() -> None:
    grounded = "Semantic search uses vector similarity to find conceptually related passages."
    answer = grounded + " The Eiffel Tower is in Paris."
    result = check_faithfulness(answer, [grounded], FakeFaithfulnessEmbeddings())

    assert result.verdict == "PARTIALLY_SUPPORTED"
    assert [sentence.verdict for sentence in result.sentences] == ["SUPPORTED", "UNSUPPORTED"]


def test_faithfulness_marks_unrelated_answer_unsupported() -> None:
    context = "Keyword search uses lexical overlap and term statistics such as TF-IDF or BM25."
    result = check_faithfulness("Quantum computers use qubits to perform computation.", [context], FakeFaithfulnessEmbeddings())

    assert result.verdict == "UNSUPPORTED"
    assert result.sentences[0].verdict == "UNSUPPORTED"


def test_retrieve_context_reranks_a_wider_candidate_pool(monkeypatch: object) -> None:
    chunks = [
        _doc("Semantic search uses vector similarity to find related passages.", index=0),
        _doc("Keyword search uses term statistics such as BM25.", index=1),
        _doc("The leave policy allows paid vacation days.", source="upload_test.txt", index=0),
    ]

    class StubStore:
        def similarity_search_with_score(self, query: str, k: int):
            self.k = k
            return [(chunks[0], 0.6), (chunks[1], 0.7), (chunks[2], 1.6)]

        def get(self, include=None):
            return {"documents": [c.page_content for c in chunks], "metadatas": [c.metadata for c in chunks]}

    # The cross-encoder prefers the semantic chunk; the first stage prefers the BM25 chunk.
    model = FakeCrossEncoder({chunks[0].page_content: 7.0, chunks[1].page_content: 1.0})
    monkeypatch.setattr(app, "get_reranker", lambda force=False: CrossEncoderReranker(model))
    store = StubStore()

    _, _, _, plain = app.retrieve_context(store, "Which search method uses BM25?", top_k=1, rerank=False)
    plain_pool = store.k
    _, _, _, reranked = app.retrieve_context(store, "Which search method uses BM25?", top_k=1, rerank=True)

    assert model.calls == 1
    assert store.k >= reranker_module.RERANK_CANDIDATES > plain_pool
    assert [doc.page_content for doc, _ in plain] == [chunks[1].page_content]
    assert [doc.page_content for doc, _ in reranked] == [chunks[0].page_content]


# ---------------------------------------------------------------------------
# Unified evaluation suite: one consolidated report over precision, recall,
# faithfulness and latency, built on top of the existing evaluation helpers.
# ---------------------------------------------------------------------------
from evaluation import evaluate_all  # noqa: E402


class _FakeEvalVectorStore:
    """Minimal vector store stand-in: only `.embeddings` is read by evaluate_all
    when scoring faithfulness; retrieval itself is monkeypatched per test."""

    embeddings = FakeFaithfulnessEmbeddings()


def test_evaluate_all_case_reports_precision_recall_and_latency(monkeypatch: object) -> None:
    expected_doc = Document(page_content="Semantic search uses vector similarity.", metadata={"source": "search_methods.txt"})
    noisy_doc = Document(page_content="Embeddings convert text into vectors.", metadata={"source": "embeddings_and_chroma.txt"})
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("semantic search", [], [], [(expected_doc, 0.9), (noisy_doc, 0.4)]))
    case = {"id": "direct_02", "question": "What is semantic search?", "expected_source": "search_methods.txt", "expected_answer_keywords": ["vector similarity"]}

    row = evaluate_all.evaluate_case(_FakeEvalVectorStore(), case, with_generation=False)

    assert row["answerable"] is True
    assert row["recall"] == 1.0
    assert row["precision"] == 0.5  # 1 of 2 retrieved passages is from the expected source
    assert row["noisy"] is True
    assert row["answer_in_context"] is True
    assert row["retrieval_ms"] >= 0.0
    assert "faithfulness" not in row  # retrieval-only run never calls generate_answer


def test_evaluate_all_case_marks_unsupported_question_rejected(monkeypatch: object) -> None:
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("capital of France", [], [], []))
    case = {"id": "no_info_01", "question": "What is the capital of France?", "expected_source": None, "expected_answer_keywords": []}

    row = evaluate_all.evaluate_case(_FakeEvalVectorStore(), case, with_generation=False)

    assert row["answerable"] is False
    assert row["rejected"] is True


def test_evaluate_all_with_generation_scores_faithfulness_and_timing(monkeypatch: object) -> None:
    expected_doc = Document(page_content="Semantic search uses vector similarity to find conceptually related passages.", metadata={"source": "search_methods.txt"})
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("semantic search", [], [], [(expected_doc, 0.9)]))
    monkeypatch.setattr(app, "generate_answer", lambda *_args, **_kwargs: "Semantic search uses vector similarity to find conceptually related passages.")
    case = {"id": "direct_02", "question": "What is semantic search?", "expected_source": "search_methods.txt", "expected_answer_keywords": ["vector similarity"]}

    row = evaluate_all.evaluate_case(_FakeEvalVectorStore(), case, with_generation=True)

    assert row["faithfulness"] == "SUPPORTED"
    assert row["generation_failed"] is False
    assert row["generation_ms"] >= 0.0


def test_evaluate_all_with_generation_flags_fallback_as_generation_failed(monkeypatch: object) -> None:
    expected_doc = Document(page_content="Semantic search uses vector similarity.", metadata={"source": "search_methods.txt"})
    monkeypatch.setattr(app, "retrieve_context", lambda *_, **_kwargs: ("semantic search", [], [], [(expected_doc, 0.9)]))
    monkeypatch.setattr(app, "generate_answer", lambda *_args, **_kwargs: app.NO_INFORMATION_RESPONSE)
    case = {"id": "direct_02", "question": "What is semantic search?", "expected_source": "search_methods.txt", "expected_answer_keywords": ["vector similarity"]}

    row = evaluate_all.evaluate_case(_FakeEvalVectorStore(), case, with_generation=True)

    # Context WAS retrieved but the model still fell back -- flagged distinctly
    # from a genuine no-information rejection so a dead Ollama service is visible.
    assert row["generation_failed"] is True
    assert row["faithfulness"] == "N/A"


def test_evaluate_all_summarize_aggregates_across_question_set() -> None:
    rows = [
        {"answerable": True, "recall": 1.0, "precision": 1.0, "noisy": False, "answer_in_context": True, "context_chars": 50, "retrieval_ms": 10.0},
        {"answerable": True, "recall": 0.0, "precision": 0.0, "noisy": True, "answer_in_context": False, "context_chars": 80, "retrieval_ms": 20.0},
        {"answerable": False, "rejected": True, "context_chars": 0, "retrieval_ms": 5.0},
    ]

    summary = evaluate_all.summarize(rows, with_generation=False)

    assert summary["answerable_cases"] == 2
    assert summary["recall"] == 0.5
    assert summary["precision"] == 0.5
    assert summary["noisy_cases"] == 1
    assert summary["no_info_rejected"] == "1/1"
    assert "mean_generation_ms" not in summary


def test_evaluate_all_summarize_reports_faithfulness_breakdown_when_requested() -> None:
    rows = [
        {"answerable": True, "recall": 1.0, "precision": 1.0, "noisy": False, "answer_in_context": True, "context_chars": 50, "retrieval_ms": 10.0, "generation_ms": 30.0, "faithfulness": "SUPPORTED", "generation_failed": False},
        {"answerable": True, "recall": 1.0, "precision": 1.0, "noisy": False, "answer_in_context": True, "context_chars": 50, "retrieval_ms": 10.0, "generation_ms": 30.0, "faithfulness": "PARTIALLY_SUPPORTED", "generation_failed": False},
    ]

    summary = evaluate_all.summarize(rows, with_generation=True)

    assert summary["faithfulness_checked"] == 2
    assert summary["faithful_rate (SUPPORTED)"] == 0.5
    assert summary["faithfulness_breakdown"] == {"SUPPORTED": 1, "PARTIALLY_SUPPORTED": 1}
    assert "generation_failed" not in summary  # no rows flagged this run
