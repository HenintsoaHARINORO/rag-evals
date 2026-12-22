from pathlib import Path
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CORPUS_DIR = DATA / "corpus"
INDEX_DIR = DATA / "idx_200_ctx_gemini768"
TRACES_PATH = DATA / "traces" / "traces.jsonl"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

OLLAMA_URL = "http://localhost:11434"
EMBED_PROVIDER = "gemini"                  # "ollama" | "gemini"
EMBED_MODEL = "gemini-embedding-2"         # gemini: gemini-embedding-2; ollama: nomic-embed-text:latest
EMBED_DIM = 768                            # 768/1536/3072 for gemini-embedding-2 (None = model default)
GEN_MODEL = "qwen3.5:9b"                  # generator
JUDGE_MODEL = "gemma4:latest"             # later: judge from a different family (Ch. 5, self-enhancement bias)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small English cross-encoder (~22M params) # multilingual cross-encoder, runs locally
RERANK_DEVICE = "cpu"
# Chunking (Table 7-1 starting point: 256 tokens / 128 overlap, approximated in words)
CHUNK_WORDS = 200
CHUNK_OVERLAP = 100

# Retrieval
FIRST_STAGE_K = 30   # candidates per retriever before fusion (favor recall)
RERANK_INPUT_K = 20  # candidates sent to the reranker
FINAL_K = 5          # chunks given to the LLM
RRF_K = 60
BM25_WEIGHT = 1.0    # fusion weights for the hybrid_w* modes
DENSE_WEIGHT = 2.0
RERANK_WEIGHT = 1.0  # weight of the reranker order when blended with the fused order

PROMPT_VERSION = "answer_v2"
