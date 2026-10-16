"""
test_explain_filters.py — lọc kỹ năng mềm chung chung + xếp mục thiếu (agent/explain.py), không cần model/DB.
"""

from agent.explain import filter_requirements, normalize_skills, rank_missing


def test_soft_skills_dropped_job_specific_kept():
    raw = ["Communication skills", "Team collaboration", "Problem-solving", "Time management", "Written and verbal communication",
           "Organizational skills", "Kỹ năng giao tiếp", "Làm việc nhóm",
           "Team leadership", "Client communication", "Negotiation", "Microsoft Excel", "Data communication protocols"]
    assert filter_requirements(normalize_skills(raw)) == [
        "Team leadership", "Client communication", "Negotiation", "Microsoft Excel", "Data communication protocols"]


def test_rank_missing_title_and_frequency_first_ties_keep_order():
    job = {"title": "Senior Java Developer",
           "description": "We use Docker daily. Docker and Kubernetes in production. Docker images. AWS is a plus."}
    assert rank_missing(["AWS", "Kubernetes", "Docker", "Java", "Terraform"], job) == \
        ["Java", "Docker", "AWS", "Kubernetes", "Terraform"]


def test_text_evidence_paraphrase_degree_and_no_false_hits():
    from agent.explain import text_evidence

    cv = "Planned lessons weekly. Cashier at Walmart. B.S. in Biology. MS Office. Excellent communicator. I'm a nurse."
    assert text_evidence("Lesson planning", cv) == "Planned lessons"
    assert text_evidence("Cashiering", cv) == "Cashier"
    assert text_evidence("Bachelor degree", cv) and text_evidence("High school diploma", cv)
    assert text_evidence("Master degree", cv) is None  # "MS Office", "I'm a" không phải thạc sĩ
    assert text_evidence("Excel", cv) is None  # không khớp "Excellent"
    assert text_evidence("Construction scheduling", cv) is None


def test_hr_check_rejects_invented_years_scores_and_levels():
    from agent.career import current_level
    from agent.hr_reasoning import check

    f = {"cv_title": "Budtender", "cv_years": 2, "cv_skills": [], "current_level": "Entry level",
         "next_level": "Associate", "gaps": [{"skill": "POS", "jobs": ["Account Executive"]}], "paths": []}
    assert check("Bạn có 2 năm kinh nghiệm, nên học POS.", f, "career") == ""
    assert check("Bạn có 10 năm kinh nghiệm, nên học POS.", f, "career") == "số năm không khớp CV"
    assert check("Khớp 0.83 với POS.", f, "career") == "lộ điểm số kỹ thuật"
    assert check("Nên học POS để hướng tới Director.", f, "career").startswith("cấp độ ngoài dữ kiện")
    assert check("Như Account Executive, nên học POS.", f, "career") == ""
    assert current_level(7, [], "Part-time budtender") == "Entry level"  # chức danh kéo cấp xuống
    assert current_level(1, [], "Store Manager") == "Entry level"  # số năm là trần
    assert current_level(None, [], "Finance Director") == "Director"
    assert current_level(28, [], "Not provided") == "Mid-Senior level"  # số năm một mình không lên Director
    assert current_level(37, [], "Finance Director") == "Director"
