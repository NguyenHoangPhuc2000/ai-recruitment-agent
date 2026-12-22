"""
fusion.py
----------
Cài đặt Reciprocal Rank Fusion (RRF) — thuật toán kết hợp nhiều bảng
xếp hạng (ranked lists) thành một bảng xếp hạng hợp nhất duy nhất, mà
KHÔNG cần chuẩn hóa điểm số giữa các phương pháp khác nhau (điều quan
trọng vì distance của pgvector và ts_rank của full-text search nằm ở
hai thang đo hoàn toàn khác nhau, không thể cộng/so sánh trực tiếp).

Tham khảo: Cormack, Clarke, Buettcher (2009) — "Reciprocal Rank Fusion
Outperforms Condorcet and Individual Rank Learning Methods" — cùng
nguồn đã trích dẫn [9] ở Chương 3 (Literature Review) của báo cáo.

Công thức:
    RRF_score(doc) = sum over each ranked list L containing doc of:
                         1 / (k + rank_L(doc))

trong đó rank_L(doc) là thứ hạng (1-indexed) của doc trong danh sách L,
và k là hằng số làm mượt (mặc định 60, theo giá trị paper gốc đề xuất
và cũng là giá trị đã nêu trong đề cương FA26AI45).
"""

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    id_key: str = "job_id",
    k: int = DEFAULT_RRF_K,
) -> list[dict]:
    """Kết hợp nhiều danh sách kết quả đã xếp hạng (mỗi danh sách là
    list[dict], đã sắp xếp theo độ liên quan giảm dần) thành một danh
    sách duy nhất theo điểm RRF.

    Args:
        ranked_lists: danh sách các bảng xếp hạng, ví dụ
            [dense_results, sparse_results]. Mỗi phần tử là 1 dict
            job posting, phải có khóa `id_key` (mặc định "job_id") để
            nhận diện cùng một document giữa các danh sách khác nhau.
        id_key: tên khóa dùng để định danh document (mặc định "job_id").
        k: hằng số làm mượt RRF (mặc định 60).

    Returns:
        list[dict]: danh sách job posting đã hợp nhất, sắp xếp giảm
        dần theo điểm RRF, mỗi dict được bổ sung thêm khóa "rrf_score".
        Thông tin hiển thị (title, company, description...) được lấy
        từ lần xuất hiện đầu tiên của document đó trong các danh sách
        đầu vào.
    """
    rrf_scores: dict[str, float] = {}
    doc_data: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = doc[id_key]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

            # Giữ lại thông tin hiển thị từ lần xuất hiện đầu tiên;
            # không ghi đè nếu document đã có mặt từ danh sách trước.
            if doc_id not in doc_data:
                doc_data[doc_id] = doc

    fused_results = []
    for doc_id, score in sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True):
        merged = dict(doc_data[doc_id])
        merged["rrf_score"] = score
        fused_results.append(merged)

    return fused_results
