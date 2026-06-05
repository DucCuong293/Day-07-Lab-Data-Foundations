from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import streamlit as st
from dotenv import load_dotenv

from src import (
    Document,
    EmbeddingStore,
    FixedSizeChunker,
    LocalEmbedder,
    OpenAIEmbedder,
    RecursiveChunker,
    SentenceChunker,
    _mock_embed,
    compute_similarity,
)

load_dotenv(override=True)

OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


DATASET = [
    ("python_intro.txt", "programming", "en", "educational"),
    ("vector_store_notes.md", "vector_store", "en", "technical_notes"),
    ("rag_system_design.md", "rag", "en", "system_design"),
    ("customer_support_playbook.txt", "support", "en", "playbook"),
    ("chunking_experiment_report.md", "chunking", "en", "experiment_report"),
    ("vi_retrieval_notes.md", "retrieval", "vi", "technical_notes"),
]

LAW_DATASET = [
    ("52_honnhan_gd.signed.md", "hon_nhan_gia_dinh", "vi", "law_ocr"),
    ("Luật Trật tự, an toàn giao thông đường bộ.md", "giao_thong_duong_bo", "vi", "law"),
    ("luat_dan_su_hinh_su.md", "dan_su_hinh_su", "vi", "law_notes"),
    ("pdf_text.txt", "dat_dai", "vi", "law_text"),
]

BENCHMARK_QUERIES = [
    {
        "query": "How do metadata filters improve retrieval precision?",
        "gold": "Metadata filters narrow the search space by fields such as department, language, source, or access level so irrelevant documents are less likely to be returned.",
        "filter": None,
        "expected_sources": {"vector_store_notes.md", "vi_retrieval_notes.md", "customer_support_playbook.txt"},
    },
    {
        "query": "Why can chunks that are too small hurt retrieval quality?",
        "gold": "Chunks that are too small can lose context, return incomplete matches, and omit the surrounding instruction or caveat needed for an accurate answer.",
        "filter": None,
        "expected_sources": {"vector_store_notes.md", "chunking_experiment_report.md", "vi_retrieval_notes.md"},
    },
    {
        "query": "What should a RAG assistant do if retrieved context is insufficient?",
        "gold": "It should say the available context is insufficient or recommend escalation instead of inventing an unsupported answer.",
        "filter": None,
        "expected_sources": {"rag_system_design.md", "customer_support_playbook.txt"},
    },
    {
        "query": "Which Python frameworks are mentioned for exposing application logic over HTTP?",
        "gold": "FastAPI, Django, and Flask.",
        "filter": {"category": "programming"},
        "expected_sources": {"python_intro.txt"},
    },
    {
        "query": "Theo ghi chú tiếng Việt, vì sao recursive chunking thường được chọn?",
        "gold": "Recursive chunking thường được chọn vì ưu tiên tách theo đoạn rồi mới tách nhỏ hơn khi cần, giúp giữ ngữ cảnh mà vẫn kiểm soát kích thước chunk.",
        "filter": {"language": "vi"},
        "expected_sources": {"vi_retrieval_notes.md"},
    },
]

LAW_BENCHMARK_QUERIES = [
    {
        "query": "Luật hôn nhân và gia đình quy định phạm vi điều chỉnh là gì?",
        "gold": "Luật quy định chế độ hôn nhân và gia đình, chuẩn mực pháp lý cho cách ứng xử giữa các thành viên gia đình, trách nhiệm của cá nhân, tổ chức, Nhà nước và xã hội trong việc xây dựng, củng cố chế độ hôn nhân và gia đình.",
        "filter": {"category": "hon_nhan_gia_dinh"},
        "expected_sources": {"52_honnhan_gd.signed.md"},
    },
    {
        "query": "Những nguyên tắc cơ bản của chế độ hôn nhân và gia đình gồm gì?",
        "gold": "Các nguyên tắc gồm hôn nhân tự nguyện, tiến bộ, một vợ một chồng, vợ chồng bình đẳng; hôn nhân giữa các dân tộc, tôn giáo được tôn trọng và bảo vệ; xây dựng gia đình ấm no, tiến bộ, hạnh phúc.",
        "filter": {"category": "hon_nhan_gia_dinh"},
        "expected_sources": {"52_honnhan_gd.signed.md"},
    },
    {
        "query": "Kết hôn là gì theo Luật hôn nhân và gia đình?",
        "gold": "Kết hôn là việc nam và nữ xác lập quan hệ vợ chồng với nhau theo quy định của Luật về điều kiện kết hôn và đăng ký kết hôn.",
        "filter": {"category": "hon_nhan_gia_dinh"},
        "expected_sources": {"52_honnhan_gd.signed.md"},
    },
    {
        "query": "Luật Trật tự, an toàn giao thông đường bộ quy định phạm vi điều chỉnh là gì?",
        "gold": "Luật quy định về quy tắc, phương tiện, người tham gia giao thông đường bộ, chỉ huy, điều khiển, tuần tra, kiểm soát, giải quyết tai nạn giao thông đường bộ và trách nhiệm quản lý liên quan.",
        "filter": {"category": "giao_thong_duong_bo"},
        "expected_sources": {"Luật Trật tự, an toàn giao thông đường bộ.md"},
    },
    {
        "query": "Cơ sở của trách nhiệm hình sự là gì?",
        "gold": "Chỉ người nào phạm một tội đã được Bộ luật Hình sự quy định mới phải chịu trách nhiệm hình sự; pháp nhân thương mại chỉ chịu trách nhiệm hình sự khi phạm tội được quy định tại Điều 76.",
        "filter": {"category": "dan_su_hinh_su"},
        "expected_sources": {"luat_dan_su_hinh_su.md"},
    },
    {
        "query": "Đất sử dụng ổn định lâu dài gồm những loại nào?",
        "gold": "Theo phần Luật Đất đai, đất sử dụng ổn định lâu dài gồm đất ở, một số loại đất nông nghiệp do cộng đồng dân cư sử dụng, đất rừng đặc dụng/phòng hộ/sản xuất do tổ chức quản lý, đất tín ngưỡng, đất tôn giáo và các trường hợp khác theo luật.",
        "filter": {"category": "dat_dai"},
        "expected_sources": {"pdf_text.txt"},
    },
]


SIMILARITY_PAIRS = [
    (
        "Kết hôn là việc nam và nữ xác lập quan hệ vợ chồng theo luật.",
        "Đăng ký kết hôn xác lập quan hệ vợ chồng hợp pháp.",
        "cao",
    ),
    (
        "Người tham gia giao thông phải chấp hành tín hiệu đèn giao thông.",
        "Đèn tín hiệu giao thông điều khiển người và phương tiện trên đường.",
        "cao",
    ),
    (
        "Trách nhiệm hình sự chỉ phát sinh khi có tội được Bộ luật Hình sự quy định.",
        "Không ai phải chịu trách nhiệm hình sự nếu hành vi không được luật hình sự quy định là tội phạm.",
        "cao",
    ),
    (
        "Đất sử dụng ổn định lâu dài gồm một số loại đất ở và đất tôn giáo.",
        "Điều kiện kết hôn yêu cầu nam nữ đủ tuổi theo luật.",
        "thấp",
    ),
    (
        "Quyền sở hữu tài sản được pháp luật dân sự bảo vệ.",
        "Xe cơ giới cần đáp ứng điều kiện an toàn kỹ thuật khi tham gia giao thông.",
        "thấp",
    ),
]

GROUP_STRATEGIES = [
    {
        "member": "Dương Đức Cường",
        "strategy": "RecursiveChunker(chunk_size=700) + lọc lĩnh vực/ngôn ngữ",
        "chunker": RecursiveChunker(chunk_size=700),
        "use_filters": True,
    },
    {
        "member": "Đinh Hoàng Nam",
        "strategy": "FixedSizeChunker(chunk_size=500, overlap=80)",
        "chunker": FixedSizeChunker(chunk_size=500, overlap=80),
        "use_filters": False,
    },
    {
        "member": "Bùi Hoàng Sơn",
        "strategy": "SentenceChunker(max_sentences_per_chunk=3)",
        "chunker": SentenceChunker(max_sentences_per_chunk=3),
        "use_filters": False,
    },
    {
        "member": "Ngô Minh Khánh",
        "strategy": "RecursiveChunker(chunk_size=500) + lọc lĩnh vực/ngôn ngữ",
        "chunker": RecursiveChunker(chunk_size=500),
        "use_filters": True,
    },
    {
        "member": "Bùi Như Kiệt",
        "strategy": "RecursiveChunker(chunk_size=900) + lọc lĩnh vực/ngôn ngữ",
        "chunker": RecursiveChunker(chunk_size=900),
        "use_filters": True,
    },
]


@dataclass
class IndexedCorpus:
    raw_documents: list[Document]
    chunk_documents: list[Document]
    store: EmbeddingStore
    embedder_name: str
    strategy_name: str


def load_sample_documents(dataset_mode: str) -> list[Document]:
    documents: list[Document] = []
    selected_dataset = []
    if dataset_mode in {"Dữ liệu lab cũ", "Tất cả"}:
        selected_dataset.extend(DATASET)
    if dataset_mode in {"Pháp luật Việt Nam", "Tất cả"}:
        selected_dataset.extend(LAW_DATASET)

    for filename, category, language, doc_type in selected_dataset:
        path = Path("data") / filename
        if not path.exists():
            continue
        documents.append(
            Document(
                id=path.stem,
                content=path.read_text(encoding="utf-8"),
                metadata={
                    "source": filename,
                    "category": category,
                    "language": language,
                    "doc_type": doc_type,
                    "extension": path.suffix.lower(),
                },
            )
        )
    return documents


def load_uploaded_documents(uploaded_files) -> list[Document]:
    documents: list[Document] = []
    for uploaded_file in uploaded_files or []:
        filename = uploaded_file.name
        suffix = Path(filename).suffix.lower()
        if suffix not in {".txt", ".md"}:
            continue
        content = uploaded_file.read().decode("utf-8", errors="replace")
        documents.append(
            Document(
                id=Path(filename).stem,
                content=content,
                metadata={
                    "source": filename,
                    "category": "uploaded",
                    "language": "unknown",
                    "doc_type": "uploaded",
                    "extension": suffix,
                },
            )
        )
    return documents


def make_chunker(strategy: str, chunk_size: int, overlap: int, max_sentences: int):
    if strategy.startswith("Fixed"):
        return FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    if strategy.startswith("Sentence"):
        return SentenceChunker(max_sentences_per_chunk=max_sentences)
    return RecursiveChunker(chunk_size=chunk_size)


def make_embedder(provider: str, openai_key: str):
    if provider.startswith("OpenAI"):
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key
        return OpenAIEmbedder(model_name=OPENAI_EMBEDDING_MODEL), f"OpenAI embeddings ({OPENAI_EMBEDDING_MODEL})"
    if provider.startswith("Local"):
        return LocalEmbedder(), "Local MiniLM"
    return _mock_embed, "Mock hashing embeddings"


def build_index(
    raw_documents: list[Document],
    strategy: str,
    chunk_size: int,
    overlap: int,
    max_sentences: int,
    provider: str,
    openai_key: str,
) -> IndexedCorpus:
    chunker = make_chunker(strategy, chunk_size, overlap, max_sentences)
    try:
        embedder, embedder_name = make_embedder(provider, openai_key)
    except Exception:
        embedder, embedder_name = _mock_embed, "Mock hashing embeddings fallback"

    chunk_documents: list[Document] = []
    for raw_doc in raw_documents:
        for chunk_index, chunk in enumerate(chunker.chunk(raw_doc.content)):
            metadata = dict(raw_doc.metadata)
            metadata["parent_doc_id"] = raw_doc.id
            metadata["chunk_index"] = chunk_index
            chunk_documents.append(
                Document(
                    id=f"{raw_doc.id}-chunk-{chunk_index}",
                    content=chunk,
                    metadata=metadata,
                )
            )

    store = EmbeddingStore(collection_name="streamlit_demo", embedding_fn=embedder)
    try:
        store.add_documents(chunk_documents)
    except Exception as exc:
        if provider.startswith("OpenAI"):
            st.warning(
                "OpenAI embeddings bị lỗi quyền/truy cập, nên app tự chuyển sang mock embeddings offline. "
                "Bạn vẫn có thể dùng OpenAI chat để sinh câu trả lời. "
                f"Lỗi gốc: {exc}"
            )
            embedder = _mock_embed
            embedder_name = "Mock hashing embeddings fallback"
            store = EmbeddingStore(collection_name="streamlit_demo_fallback", embedding_fn=embedder)
            store.add_documents(chunk_documents)
        else:
            raise
    return IndexedCorpus(raw_documents, chunk_documents, store, embedder_name, strategy)


def build_mock_store_for_chunker(raw_documents: list[Document], chunker) -> tuple[EmbeddingStore, list[Document]]:
    chunk_documents: list[Document] = []
    for raw_doc in raw_documents:
        for chunk_index, chunk in enumerate(chunker.chunk(raw_doc.content)):
            metadata = dict(raw_doc.metadata)
            metadata["parent_doc_id"] = raw_doc.id
            metadata["chunk_index"] = chunk_index
            chunk_documents.append(
                Document(
                    id=f"{raw_doc.id}-chunk-{chunk_index}",
                    content=chunk,
                    metadata=metadata,
                )
            )

    store = EmbeddingStore(collection_name="group_strategy_demo", embedding_fn=_mock_embed)
    store.add_documents(chunk_documents)
    return store, chunk_documents


def extractive_answer(question: str, results: list[dict]) -> str:
    if not results:
        return "Không tìm thấy context phù hợp trong knowledge base."

    keywords = {
        token.lower().strip(".,?!:;()[]{}\"'")
        for token in question.split()
        if len(token.strip(".,?!:;()[]{}\"'")) >= 4
    }
    selected_sentences: list[str] = []
    for result in results:
        sentences = [
            sentence.strip()
            for sentence in result["content"].replace("\n", " ").split(". ")
            if sentence.strip()
        ]
        for sentence in sentences:
            normalized = sentence.lower()
            if any(keyword in normalized for keyword in keywords):
                selected_sentences.append(sentence.rstrip(".") + ".")
            if len(selected_sentences) >= 3:
                break
        if len(selected_sentences) >= 3:
            break

    if not selected_sentences:
        preview = " ".join(results[0]["content"].split())[:450]
        return f"Context phù hợp nhất: {preview}"
    return " ".join(selected_sentences)


def openai_answer(question: str, results: list[dict], api_key: str) -> str:
    if not api_key:
        return extractive_answer(question, results)
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        context = "\n\n".join(
            f"[{idx}] source={item['metadata'].get('source')} score={item['score']:.4f}\n{item['content']}"
            for idx, item in enumerate(results, start=1)
        )
        response = client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là trợ lý tra cứu văn bản luật. Chỉ trả lời dựa trên context được cung cấp. "
                        "Nếu context không đủ hoặc không rõ, hãy nói rõ là chưa đủ căn cứ. "
                        "Không tự bịa điều luật ngoài context."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Câu hỏi:\n{question}\n\nContext đã truy xuất:\n{context}",
                },
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        return f"OpenAI call bị lỗi, app chuyển sang trả lời trích xuất offline.\n\n{extractive_answer(question, results)}\n\nLỗi: {exc}"


def filter_dict(category: str, language: str) -> dict | None:
    selected = {}
    if category not in {"All", "Tất cả"}:
        selected["category"] = category
    if language not in {"All", "Tất cả"}:
        selected["language"] = language
    return selected or None


def score_results(results: list[dict], expected_sources: set[str]) -> int:
    if not results:
        return 0
    if results[0]["metadata"].get("source") in expected_sources:
        return 2
    if any(item["metadata"].get("source") in expected_sources for item in results[:3]):
        return 1
    return 0


def result_rows(results: list[dict]) -> list[dict]:
    rows = []
    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]
        rows.append(
            {
                "hạng": index,
                "điểm liên quan": round(result["score"], 4),
                "nguồn": metadata.get("source"),
                "lĩnh vực": metadata.get("category"),
                "ngôn ngữ": metadata.get("language"),
                "chunk": metadata.get("chunk_index"),
                "xem trước": " ".join(result["content"].split())[:160],
            }
        )
    return rows


st.set_page_config(page_title="Demo RAG Tra Cứu Luật", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #111827;
        --muted: #5b6472;
        --line: #cfd7e3;
        --panel: #ffffff;
        --panel-soft: #f8fafc;
        --accent: #0f766e;
        --accent-strong: #115e59;
        --blue: #2563eb;
        --sidebar: #162033;
        --sidebar-soft: #202b42;
    }
    .stApp {
        background:
            linear-gradient(180deg, #eaf0f6 0%, #f4f6f9 280px, #eef2f6 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(234, 240, 246, 0.92);
        border-bottom: 1px solid rgba(207, 215, 227, 0.65);
    }
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid #0f172a;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stCaptionContainer {
        color: #e7edf6;
    }
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #f8fafc;
        color: #111827;
        border-color: #94a3b8;
    }
    [data-testid="stSidebar"] .stSlider [data-testid="stThumbValue"] {
        color: #111827;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }
    .app-header {
        border: 1px solid var(--line);
        background: linear-gradient(135deg, #0f172a 0%, #1f3a5f 48%, #0f766e 100%);
        color: #f8fafc;
        border-radius: 8px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 14px 32px rgba(15, 23, 42, 0.16);
    }
    .app-header h1 {
        font-size: 2rem;
        line-height: 1.15;
        margin: 0 0 8px 0;
        letter-spacing: 0;
    }
    .app-header p {
        margin: 0;
        color: #dbeafe;
        max-width: 920px;
        font-size: 0.98rem;
    }
    .status-strip {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin: 8px 0 18px 0;
    }
    .status-pill {
        border: 1px solid #b8c2d1;
        background: #ffffff;
        color: #334155;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.86rem;
    }
    .status-pill strong { color: var(--accent-strong); }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 12px 14px;
        box-shadow: 0 8px 22px rgba(30, 41, 59, 0.07);
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-weight: 650;
    }
    [data-testid="stMetricValue"] {
        color: #0f172a;
        font-size: 1.28rem;
        font-weight: 800;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        background: #e2e8f0;
        border: 1px solid #cbd5e1;
        border-radius: 6px 6px 0 0;
        color: #334155;
        margin-right: 4px;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        background: #ffffff;
        color: var(--accent-strong);
        border-bottom-color: #ffffff;
        font-weight: 700;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 8px 22px rgba(30, 41, 59, 0.06);
    }
    .stExpander {
        border-color: #cbd5e1;
        background: #ffffff;
        border-radius: 8px;
    }
    .small-muted { color: var(--muted); font-size: 0.9rem; }
    .trace-box {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 12px 14px;
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        min-height: 105px;
        color: #1f2937;
        box-shadow: 0 8px 22px rgba(30, 41, 59, 0.06);
    }
    .trace-box b {
        color: var(--accent-strong);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="app-header">
        <h1>Demo Trợ Lý Tra Cứu Văn Bản Luật Bằng RAG</h1>
        <p>Ứng dụng mô phỏng toàn bộ lab: nạp văn bản luật, chia chunk, tạo vector, tìm kiếm theo ngữ nghĩa, lọc metadata, sinh câu trả lời và đánh giá chất lượng truy xuất.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("1. Nguồn dữ liệu")
    st.caption("Chọn bộ văn bản để app lập chỉ mục. Với demo luật, nên để 'Pháp luật Việt Nam'.")
    use_sample = st.checkbox("Dùng dữ liệu có sẵn trong thư mục data/", value=True)
    dataset_mode = st.selectbox("Bộ dữ liệu", ["Pháp luật Việt Nam", "Dữ liệu lab cũ", "Tất cả"], index=0)
    uploaded_files = st.file_uploader("Bổ sung file .txt/.md khác", type=["txt", "md"], accept_multiple_files=True)

    st.subheader("2. Chiến lược chia nhỏ văn bản")
    st.caption("Recursive phù hợp nhất cho văn bản luật vì ưu tiên giữ điều/khoản/đoạn trước khi tách nhỏ hơn.")
    strategy = st.selectbox(
        "Cách chunk",
        [
            "Recursive - ưu tiên đoạn/điều khoản",
            "Fixed size - chia theo độ dài",
            "Sentence - chia theo câu",
        ],
        index=0,
    )
    chunk_size = st.slider("Độ dài chunk mục tiêu", 250, 1200, 700, 50)
    overlap = st.slider("Overlap cho Fixed size", 0, 200, 80, 10)
    max_sentences = st.slider("Số câu mỗi chunk", 1, 6, 3, 1)

    st.subheader("3. Biểu diễn vector")
    st.caption("Mock embeddings chạy offline. OpenAI embeddings chỉ dùng khi project của bạn có quyền model embedding.")
    provider_options = [
        "Mock embeddings (offline)",
        "Local MiniLM (nếu đã cài sentence-transformers)",
        "OpenAI embeddings (cần quyền model)",
    ]
    env_provider = os.getenv("EMBEDDING_PROVIDER", "mock").strip().lower()
    provider_index = 2 if env_provider == "openai" else 1 if env_provider == "local" else 0
    provider = st.selectbox("Cách tạo embedding để tìm kiếm", provider_options, index=provider_index)
    openai_key = st.text_input("Khóa API OpenAI", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    st.caption(f"Mô hình sinh câu trả lời: {OPENAI_CHAT_MODEL}")
    st.caption(f"Mô hình embedding nếu dùng OpenAI: {OPENAI_EMBEDDING_MODEL}")

    st.subheader("4. Cách sinh câu trả lời")
    st.caption("Offline chỉ trích câu từ tài liệu. OpenAI chat dùng GPT để diễn giải từ các chunk đã truy xuất.")
    answer_modes = ["Trích xuất offline", "OpenAI chat (GPT-4o mini)"]
    has_openai_key = bool(openai_key.strip())
    answer_mode = st.selectbox("Chế độ trả lời", answer_modes, index=1 if has_openai_key else 0)

raw_docs = []
if use_sample:
    raw_docs.extend(load_sample_documents(dataset_mode))
raw_docs.extend(load_uploaded_documents(uploaded_files))

if not raw_docs:
    st.warning("Chưa có văn bản nào được nạp. Hãy bật dữ liệu mẫu hoặc upload file .txt/.md.")
    st.stop()

corpus = build_index(raw_docs, strategy, chunk_size, overlap, max_sentences, provider, openai_key)
avg_chunk_len = (
    sum(len(doc.content) for doc in corpus.chunk_documents) / len(corpus.chunk_documents)
    if corpus.chunk_documents
    else 0
)

st.markdown(
    f"""
    <div class="status-strip">
        <span class="status-pill"><strong>{len(corpus.raw_documents)}</strong> văn bản đã nạp</span>
        <span class="status-pill"><strong>{len(corpus.chunk_documents)}</strong> chunks đã lập chỉ mục</span>
        <span class="status-pill"><strong>{corpus.strategy_name}</strong> chiến lược chia chunk</span>
        <span class="status-pill"><strong>{corpus.embedder_name}</strong></span>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(5)
metric_cols[0].metric("Văn bản", len(corpus.raw_documents))
metric_cols[1].metric("Số chunk", len(corpus.chunk_documents))
metric_cols[2].metric("Độ dài TB/chunk", f"{avg_chunk_len:.0f}")
metric_cols[3].metric("Chiến lược", corpus.strategy_name)
metric_cols[4].metric("Kiểu embedding", corpus.embedder_name)

warmup_tab, search_tab, chunk_tab, similarity_tab, benchmark_tab, group_tab, trace_tab = st.tabs(
    [
        "Tổng quan",
        "Hỏi đáp & truy xuất",
        "Kiểm tra chunks",
        "Độ tương đồng",
        "Đánh giá",
        "So sánh chiến lược",
        "Luồng xử lý",
    ]
)

with warmup_tab:
    st.subheader("Ứng dụng này đang làm gì?")
    st.info(
        "Bạn đưa vào các văn bản luật (.md/.txt). App chia văn bản thành các đoạn nhỏ, "
        "biến mỗi đoạn thành vector, lưu vào vector store, rồi khi bạn hỏi thì app tìm các "
        "đoạn liên quan nhất và dùng chúng để tạo câu trả lời."
    )
    st.markdown(
        """
        **Khi nào chọn chức năng nào?**

        - **Hỏi đáp & truy xuất**: dùng khi muốn hỏi một câu luật và xem app lấy căn cứ từ đoạn nào.
        - **Kiểm tra chunks**: dùng khi muốn biết văn bản bị chia nhỏ ra sao, có bị cắt sai điều/khoản không.
        - **Độ tương đồng**: dùng để hiểu vì sao hai câu/chunk được xem là giống hoặc khác nhau.
        - **Đánh giá**: dùng để kiểm thử chất lượng tìm kiếm bằng bộ câu hỏi cố định.
        - **So sánh chiến lược**: dùng để xem cách chia chunk/lọc metadata nào hiệu quả hơn.
        - **Luồng xử lý**: dùng khi demo tổng quan pipeline Văn bản -> Chunks -> Kho vector -> Câu trả lời.

        **Cách đọc kết quả nhanh**

        - Điểm truy xuất càng cao thì câu hỏi càng giống chunk đó về mặt embedding.
        - Nguồn top-1 là file app tin là liên quan nhất; top-3 giúp kiểm tra app có tìm đúng vùng luật không.
        - Nếu dùng OpenAI chat, GPT chỉ diễn giải từ các chunk đã lấy; nếu chunk sai thì câu trả lời cũng dễ sai.
        """
    )

    law_categories = {"hon_nhan_gia_dinh", "giao_thong_duong_bo", "dan_su_hinh_su", "dat_dai"}
    law_docs = [doc for doc in corpus.raw_documents if doc.metadata.get("category") in law_categories]
    if law_docs:
        st.markdown("#### Bộ dữ liệu luật đang dùng")
        st.caption("Đây là 4 nguồn chính app đang lập chỉ mục cho demo tra cứu luật.")
        st.dataframe(
            [
                {
                    "file": doc.metadata.get("source"),
                    "lĩnh vực": doc.metadata.get("category"),
                    "loại dữ liệu": doc.metadata.get("doc_type"),
                    "số ký tự": len(doc.content),
                }
                for doc in law_docs
            ],
            use_container_width=True,
            hide_index=True,
        )

    warm_left, warm_right = st.columns(2)
    with warm_left:
        st.markdown("#### Cosine similarity là gì?")
        st.write(
            "Cosine similarity đo độ gần nhau giữa hai vector embedding. "
            "Trong demo này, điểm càng cao thì câu hỏi và chunk văn bản càng có khả năng liên quan."
        )
        st.markdown(
            """
            ```text
            similarity = dot(a, b) / (||a|| * ||b||)
            ```
            """
        )
        st.write(
            "Retrieval hoạt động bằng cách embed câu hỏi, so sánh với vector của các chunk đã lưu, rồi xếp hạng theo điểm."
        )

    with warm_right:
        st.markdown("#### Công thức tính số chunk")
        doc_length = st.number_input("Độ dài văn bản", min_value=1, value=10_000, step=100)
        math_chunk_size = st.number_input("chunk_size", min_value=1, value=500, step=50)
        math_overlap = st.number_input("overlap", min_value=0, value=50, step=10)
        if math_overlap >= math_chunk_size:
            st.error("overlap phải nhỏ hơn chunk_size.")
        else:
            expected_chunks = int((doc_length - math_overlap + (math_chunk_size - math_overlap) - 1) // (math_chunk_size - math_overlap))
            st.metric("Số chunk dự kiến", expected_chunks)
            st.code(
                f"ceil(({doc_length} - {math_overlap}) / ({math_chunk_size} - {math_overlap})) = {expected_chunks}",
                language="text",
            )

    st.markdown("#### Checklist các phần lab được mô phỏng")
    st.dataframe(
        [
            {"Yêu cầu lab": "Khởi động", "App thể hiện ở đâu": "Tab Tổng quan: độ tương đồng cosine + công thức tính số chunk"},
            {"Yêu cầu lab": "Code lõi", "App thể hiện ở đâu": "Các control gọi trực tiếp src/chunking.py, src/store.py, src/agent.py"},
            {"Yêu cầu lab": "Chọn tài liệu", "App thể hiện ở đâu": "Tab Kiểm tra chunks"},
            {"Yêu cầu lab": "Dự đoán độ tương đồng", "App thể hiện ở đâu": "Tab Độ tương đồng"},
            {"Yêu cầu lab": "Câu hỏi đánh giá", "App thể hiện ở đâu": "Tab Đánh giá"},
            {"Yêu cầu lab": "So sánh nhóm", "App thể hiện ở đâu": "Tab So sánh chiến lược"},
            {"Yêu cầu lab": "Trả lời RAG", "App thể hiện ở đâu": "Tab Hỏi đáp & truy xuất"},
        ],
        use_container_width=True,
        hide_index=True,
    )

with search_tab:
    st.subheader("Hỏi đáp trên văn bản luật")
    st.info(
        "Nhập câu hỏi ở ô bên dưới. Nếu câu hỏi thuộc một mảng luật cụ thể, hãy chọn bộ lọc tương ứng "
        "ở bên phải để app chỉ tìm trong nhóm văn bản đó. Ví dụ hỏi về kết hôn thì chọn "
        "`hon_nhan_gia_dinh`; hỏi về đất thì chọn `dat_dai`."
    )
    left, right = st.columns([0.7, 0.3])
    with right:
        categories = ["Tất cả"] + sorted({doc.metadata.get("category", "") for doc in corpus.chunk_documents})
        languages = ["Tất cả"] + sorted({doc.metadata.get("language", "") for doc in corpus.chunk_documents})
        category = st.selectbox("Lọc theo lĩnh vực luật", categories)
        language = st.selectbox("Lọc theo ngôn ngữ", languages)
        top_k = st.slider("Số chunk trả về", 1, 8, 3, 1)
        st.caption(
            "Nếu không chắc câu hỏi thuộc luật nào, để `Tất cả`. Nếu muốn kết quả chính xác hơn, chọn đúng lĩnh vực."
        )
    with left:
        default_query = (
            "Điều kiện kết hôn theo Luật hôn nhân và gia đình là gì?"
            if dataset_mode == "Pháp luật Việt Nam"
            else "How do metadata filters improve retrieval precision?"
        )
        query = st.text_input(
            "Câu hỏi",
            value=default_query,
        )
        metadata_filter = filter_dict(category, language)
        results = corpus.store.search_with_filter(query, top_k=top_k, metadata_filter=metadata_filter)

        if answer_mode.startswith("OpenAI"):
            answer = openai_answer(query, results, openai_key)
        else:
            answer = extractive_answer(query, results)

        st.subheader("Câu trả lời")
        st.write(answer)

    st.subheader("Các chunk được truy xuất")
    st.caption("Bảng này cho biết app đã dựa vào đoạn nào, từ file nào, với điểm liên quan bao nhiêu.")
    st.dataframe(result_rows(results), use_container_width=True, hide_index=True)
    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]
        with st.expander(f"Hạng {index}: {metadata.get('source')} / chunk {metadata.get('chunk_index')}"):
            st.write(result["content"])
            st.json(metadata)

with chunk_tab:
    st.subheader("Kiểm tra dữ liệu và chunks")
    st.info(
        "Tab này dùng để kiểm tra chất lượng chuẩn bị dữ liệu. Với văn bản luật, chunk tốt nên giữ được "
        "một điều/khoản hoặc một nhóm ý liên quan, không cắt ngang câu quá nhiều."
    )
    st.markdown("#### Văn bản đã nạp")
    st.dataframe(
        [
            {
                "id": doc.id,
                "nguồn": doc.metadata.get("source"),
                "lĩnh vực": doc.metadata.get("category"),
                "ngôn ngữ": doc.metadata.get("language"),
                "số ký tự": len(doc.content),
            }
            for doc in corpus.raw_documents
        ],
        use_container_width=True,
        hide_index=True,
    )

    selected_source = st.selectbox(
        "Chọn văn bản để xem chunks",
        sorted({doc.metadata.get("source") for doc in corpus.chunk_documents}),
    )
    selected_chunks = [
        doc for doc in corpus.chunk_documents if doc.metadata.get("source") == selected_source
    ]
    st.caption(f"{len(selected_chunks)} chunks từ {selected_source}")
    for doc in selected_chunks:
        with st.expander(f"Chunk {doc.metadata.get('chunk_index')} / {len(doc.content)} ký tự"):
            st.write(doc.content)
            st.json(doc.metadata)

with similarity_tab:
    st.subheader("Thử nghiệm độ tương đồng cosine")
    st.write(
        "Tab này giúp hiểu vì sao app xem hai đoạn văn là gần nhau hay xa nhau. "
        "Bạn có thể xem 5 cặp câu mẫu hoặc tự nhập 2 câu để tính điểm tương đồng."
    )

    similarity_rows = []
    for index, (sentence_a, sentence_b, prediction) in enumerate(SIMILARITY_PAIRS, start=1):
        score = compute_similarity(_mock_embed(sentence_a), _mock_embed(sentence_b))
        similarity_rows.append(
            {
                "cặp": index,
                "dự đoán": prediction,
                "điểm thực tế": round(score, 4),
                "câu A": sentence_a,
                "câu B": sentence_b,
            }
        )
    st.dataframe(similarity_rows, use_container_width=True, hide_index=True)

    st.markdown("#### Tự thử 2 câu bất kỳ")
    custom_left, custom_right = st.columns(2)
    with custom_left:
        sentence_a = st.text_area(
            "Câu A",
            value="Người tham gia giao thông đường bộ phải chấp hành quy tắc giao thông.",
            height=90,
        )
    with custom_right:
        sentence_b = st.text_area(
            "Câu B",
            value="Luật giao thông quy định trách nhiệm của người điều khiển phương tiện.",
            height=90,
        )
    custom_score = compute_similarity(_mock_embed(sentence_a), _mock_embed(sentence_b))
    st.metric("Độ tương đồng cosine", f"{custom_score:.4f}")
    st.caption("Điểm này dùng mock embeddings offline, nên không tốn API và luôn chạy được.")

with benchmark_tab:
    st.subheader("Đánh giá chất lượng retrieval")
    st.info(
        "Phần đánh giá dùng các câu hỏi cố định có đáp án chuẩn và nguồn đúng. "
        "Mỗi câu được chấm 2 điểm nếu top-1 đúng nguồn, 1 điểm nếu top-3 có nguồn đúng, 0 điểm nếu không tìm được."
    )
    active_benchmarks = LAW_BENCHMARK_QUERIES if dataset_mode == "Pháp luật Việt Nam" else BENCHMARK_QUERIES
    benchmark_rows = []
    for index, benchmark in enumerate(active_benchmarks, start=1):
        results = corpus.store.search_with_filter(
            benchmark["query"],
            top_k=3,
            metadata_filter=benchmark["filter"],
        )
        benchmark_rows.append(
            {
                "câu": index,
                "điểm": score_results(results, benchmark["expected_sources"]),
                "nguồn top-1": results[0]["metadata"].get("source") if results else None,
                "top-3 có nguồn đúng": any(
                    item["metadata"].get("source") in benchmark["expected_sources"]
                    for item in results[:3]
                ),
                "bộ lọc": benchmark["filter"],
                "câu hỏi": benchmark["query"],
            }
        )
    st.dataframe(benchmark_rows, use_container_width=True, hide_index=True)
    max_score = len(active_benchmarks) * 2
    st.metric("Điểm đánh giá", f"{sum(row['điểm'] for row in benchmark_rows)}/{max_score}")

with group_tab:
    st.subheader("So sánh cách chia chunk và lọc metadata")
    st.write(
        "Tab này chạy cùng một bộ văn bản và cùng bộ câu hỏi đánh giá, nhưng thay đổi cách chia chunk/lọc metadata. "
        "Mục tiêu là thấy phương án nào lấy đúng căn cứ luật tốt hơn."
    )

    active_benchmarks = LAW_BENCHMARK_QUERIES if dataset_mode == "Pháp luật Việt Nam" else BENCHMARK_QUERIES
    group_rows = []
    for candidate in GROUP_STRATEGIES:
        group_store, group_chunks = build_mock_store_for_chunker(corpus.raw_documents, candidate["chunker"])
        total_score = 0
        top3_relevant = 0
        detail_scores = []

        for benchmark in active_benchmarks:
            metadata_filter = benchmark["filter"] if candidate["use_filters"] else None
            strategy_results = group_store.search_with_filter(
                benchmark["query"],
                top_k=3,
                metadata_filter=metadata_filter,
            )
            query_score = score_results(strategy_results, benchmark["expected_sources"])
            total_score += query_score
            detail_scores.append(query_score)
            if any(
                item["metadata"].get("source") in benchmark["expected_sources"]
                for item in strategy_results[:3]
            ):
                top3_relevant += 1

        group_rows.append(
            {
                "thành viên": candidate["member"],
                "chiến lược": candidate["strategy"],
                "số chunk": len(group_chunks),
                "điểm": f"{total_score}/{len(active_benchmarks) * 2}",
                "top-3 đúng nguồn": f"{top3_relevant}/{len(active_benchmarks)}",
                "điểm từng câu": detail_scores,
            }
        )

    st.dataframe(group_rows, use_container_width=True, hide_index=True)
    best_score = max(int(row["điểm"].split("/")[0]) for row in group_rows)
    best_members = [row["thành viên"] for row in group_rows if int(row["điểm"].split("/")[0]) == best_score]
    st.success(
        f"Điểm cao nhất: {best_score}/{len(active_benchmarks) * 2}. "
        f"Chiến lược tốt nhất: {', '.join(best_members)}. "
        "Thông thường recursive chunking kết hợp lọc metadata cho kết quả ổn nhất với văn bản luật dài."
    )

with trace_tab:
    st.subheader("Luồng xử lý của app")
    st.info(
        "Đây là phần nên dùng khi bạn demo tổng quan: cho người xem thấy dữ liệu đi qua từng bước "
        "từ văn bản luật thô đến câu trả lời có căn cứ."
    )
    trace_cols = st.columns(4)
    trace_cols[0].markdown(
        "<div class='trace-box'><b>1. Văn bản đầu vào</b><br>"
        f"{len(corpus.raw_documents)} file .txt/.md có metadata nguồn/lĩnh vực/ngôn ngữ</div>",
        unsafe_allow_html=True,
    )
    trace_cols[1].markdown(
        "<div class='trace-box'><b>2. Chia chunk</b><br>"
        f"{corpus.strategy_name}, {len(corpus.chunk_documents)} chunk được lập chỉ mục</div>",
        unsafe_allow_html=True,
    )
    trace_cols[2].markdown(
        "<div class='trace-box'><b>3. Truy xuất</b><br>"
        "Câu hỏi được embed, so sánh vector, rồi lọc metadata nếu cần</div>",
        unsafe_allow_html=True,
    )
    trace_cols[3].markdown(
        "<div class='trace-box'><b>4. Trả lời</b><br>"
        f"{answer_mode} tạo câu trả lời dựa trên các chunk đã lấy</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Trạng thái pipeline hiện tại")
    st.json(
        {
            "van_ban": len(corpus.raw_documents),
            "chunks": len(corpus.chunk_documents),
            "chien_luoc_chunk": corpus.strategy_name,
            "embedding_backend": corpus.embedder_name,
            "che_do_tra_loi": answer_mode,
        }
    )
