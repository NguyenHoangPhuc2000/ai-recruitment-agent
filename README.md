# AI Recruitment Agent System (Capstone Project)

Hệ thống hỗ trợ tuyển dụng thông minh sử dụng RAG, Local LLM (Qwen2.5/Llama3.1) và Agentic Framework (LangGraph).

## Cấu trúc phân công:
- **src/parsers/**: Phụ trách bởi Khánh (Parse dữ liệu CV/JD).
- **src/embeddings/**: Phụ trách bởi Thắng (Vector DB Qdrant & Embeddings).
- **src/agent/**: Phụ trách bởi Phúc (LangGraph Agent core, Reranking & Local LLM Integration).

## Quy trình làm việc với Git:
1. Không commit trực tiếp vào nhánh `main`.
2. Tạo nhánh riêng theo định dạng: `feature/<tên-thành-viên>-<tên-tính-năng>`.
3. Tạo Pull Request (PR) để Leader (Phúc) review trước khi merge vào `main`.
docker run --rm -d --name postgres-vector-temp -p 5432:5432 --volumes-from postgres-vector pgvector/pgvector:pg16
$env:CUDA_VISIBLE_DEVICES = "-1"
cd "C:\Users\jadel\OneDrive\Desktop\New folder (2)\Slot 4 Kanji 4_1739166034\ai-recruitment-agent\src"
python -m agent.workflow --n-samples 5