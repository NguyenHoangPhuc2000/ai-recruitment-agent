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
