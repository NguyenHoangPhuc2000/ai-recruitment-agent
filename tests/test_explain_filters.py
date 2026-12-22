from agent.explain import filter_requirements, normalize_skills, rank_requirements


def test_soft_skills_dropped_job_specific_kept():
    raw = ["Communication skills", "Team collaboration", "Problem-solving", "Time management", "Written and verbal communication",
           "Organizational skills", "Kỹ năng giao tiếp", "Làm việc nhóm",
           "Team leadership", "Client communication", "Negotiation", "Microsoft Excel", "Data communication protocols"]
    assert filter_requirements(normalize_skills(raw)) == [
        "Team leadership", "Client communication", "Negotiation", "Microsoft Excel", "Data communication protocols"]


def test_tasks_and_traits_dropped_real_skills_kept():
    drop = ["Develop RESTful APIs", "ensure code reliability", "developing", "Building scalable applications", "Work with MongoDB",
            "responsible", "Proactive", "Technical", "Overseeing vendors", "Identifies risks", "Support PoC"]
    keep = ["RESTful APIs", "Team leadership", "Talent acquisition", "Building codes", "Balance sheet reconciliation", "US GAAP",
            "Lead generation", "Design patterns", "Management accounting", "Performance tuning", "Troubleshooting", "Teaching",
            "Integration testing", "Development", "Technical writing", "Creative writing", "Working capital", "Support desk", "Building materials",
            "Driving license", "Articulate Storyline"]
    assert filter_requirements(drop + keep) == keep


def test_broken_brackets_split_whole_ones_kept():
    assert normalize_skills(["cloud platforms (AWS", "Azure", "or GCP)", "…", "React (Hooks, Context)", "C/C#"]) == \
        ["cloud platforms", "AWS", "Azure", "GCP", "React (Hooks, Context)", "C/C#"]


def test_vietnamese_experience_requirement_is_not_a_skill():
    assert filter_requirements(["2 năm kinh nghiệm", "Ít nhất 6 tháng thực tập", "3+ years experience", "Kinh nghiệm", "Kế toán"]) == ["Kế toán"]


def test_rank_requirements_title_and_frequency_first_ties_keep_order():
    job = {"title": "Senior Java Developer",
           "description": "We use Docker daily. Docker and Kubernetes in production. Docker images. AWS is a plus."}
    assert rank_requirements(["AWS", "Kubernetes", "Docker", "Java", "Terraform"], job) == \
        ["Java", "Docker", "AWS", "Kubernetes", "Terraform"]


def test_rank_requirements_puts_knowledge_before_traits_but_title_first():
    from agent.explain import _skill_rank_weights

    w, _ = _skill_rank_weights()
    u = w / (w @ w) ** 0.5
    emb = {"trusted partner": -u, "Kafka": u, "Backend": -u}
    assert rank_requirements(["trusted partner", "Kafka", "Backend"], {"title": "Backend Engineer", "description": ""}, emb) == \
        ["Backend", "Kafka", "trusted partner"]


def test_text_evidence_paraphrase_degree_and_no_false_hits():
    from agent.explain import text_evidence

    cv = "Planned lessons weekly. Cashier at Walmart. B.S. in Biology. MS Office. Excellent communicator. I'm a nurse."
    assert text_evidence("Lesson planning", cv) == "Planned lessons"
    assert text_evidence("Cashiering", cv) == "Cashier"
    assert text_evidence("Bachelor degree", cv) and text_evidence("High school diploma", cv)
    assert text_evidence("Master degree", cv) is None  # "MS Office", "I'm a" không phải thạc sĩ
    assert text_evidence("Excel", "Excellent communicator.") is None  # không khớp "Excellent"
    assert text_evidence("Excel", cv) == "MS Office"  # nhóm đồng nghĩa Office
    assert text_evidence("Construction scheduling", cv) is None


def test_text_evidence_resume_csv_ligature_and_degree_abbreviation():
    from agent.explain import text_evidence

    cv = "Core: E-health records, MS-o*ce and other o*ce tools. B.E. in Mechanical Engineering."
    assert text_evidence("Microsoft Office", cv)  # "o*ce" = "office" (Resume.csv mất ký tự ghép ffi)
    assert text_evidence("Microsoft Office", "Wrote *Beta notes.") is None  # "*" đầu từ không phải ligature
    assert text_evidence("B.S", "Bachelor of Engineering in Mechanics")  # yêu cầu viết tắt, CV có Bachelor
    assert text_evidence("B.S", "High school graduate") is None
    assert text_evidence("BA", "Bachelor of Arts") is None  # "BA" trần không coi là bằng (business analyst)


def test_hr_check_rejects_matched_skill_called_missing():
    from agent.hr_reasoning import check

    f = {"cv_title": "Staff Accountant", "cv_years": 19, "cv_skills": ["Excel"], "job_title": "Sale Accountant",
         "matched": [["Bachelor degree", "CV ghi: CV có bằng Bachelor"], ["Accounting", "nguyên văn trong CV"]],
         "missing": ["Advanced Accounting", "Sharp calculation"]}
    assert check("Tuy nhiên, thiếu Bachelor degree và Sharp calculation.", f, "explain") \
        == "ghi đã đáp ứng thành còn thiếu: Bachelor degree"
    assert check("Bạn có Bachelor degree. Chưa thấy Sharp calculation trong CV.", f, "explain") == ""
    assert check("Bạn có Accounting nhưng chưa thấy Advanced Accounting.", f, "explain") == ""  # tên chứa kỹ năng đã có

def test_explain_never_calls_llm(monkeypatch):
    import agent.explain as E
    from agent.hr_reasoning import generate, generate_stream

    monkeypatch.setattr(E, "llm_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("không gọi LLM")))
    f = {"cv_title": "A", "cv_years": 3, "cv_skills": [], "job_title": "B", "job_level": "", "matched": [["Excel", "x"]],
         "missing": ["Go"]}
    g = generate("explain", f, model="any")
    assert g["source"] == "template" and "Chưa thấy trong CV: Go" in g["text"]
    assert list(generate_stream("explain", f, model="any"))[-1]["final"]["text"] == g["text"]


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


def test_text_evidence_synonyms_lemma_and_sections():
    from agent.explain import text_evidence

    cv = ("Key Cashier Lead.   Reduced operating costs by 37% in two years.   Supplier Management\n"
          "Verify medical benefits and eligibility.   Posted journal entry for accruals.   SET DESIGNER   Summary   Visual")
    assert text_evidence("Cash handling", cv) == "Cashier"
    assert text_evidence("Cost savings", cv) == "Reduced operating costs"
    assert text_evidence("Supplier relationship management", cv) == "Supplier Management"
    assert text_evidence("Insurance verification", cv) == "Verify medical benefits"
    assert text_evidence("Journal entries", cv) == "journal entry"
    assert text_evidence("Visual design", cv) is None  # không ghép chữ của 2 mục CV
    assert text_evidence("Cost accounting", cv) is None and text_evidence("Microsoft Office", cv) is None


def test_text_evidence_ation_abbreviations_and_vietnamese():
    from agent.explain import text_evidence

    assert text_evidence("Lead generation", "Generated 40 qualified leads per month.")  # -ation ~ -ated
    assert text_evidence("Contract negotiation", "Negotiated annual contracts.")
    assert text_evidence("Medication administration", "Administered medications daily.")
    assert text_evidence("Accounts payable", "Managed the full AP cycle.") == "AP"  # viết đầy đủ ~ viết tắt
    assert text_evidence("Accounts payable", "Used an app to map routes.") is None  # "ap" thường / trong từ khác: không khớp
    assert text_evidence("Programmable logic controllers", "Modified PLCs on two lines.") == "PLCs"
    assert text_evidence("SEO", "Did search engine optimization for the blog.")  # viết tắt ~ viết đầy đủ
    assert text_evidence("Quản lý kho", "Phụ trách quản lý hàng tồn kho cho ba chi nhánh.")  # tiếng Việt: đủ từ, cùng dòng
    assert text_evidence("Kế toán thuế", "Kế toán tổng hợp.\nNộp tờ khai thuế hằng tháng.") is None  # khác dòng: không ghép
    assert text_evidence("Quản lý kho", "Quản lý đội bán hàng 10 người.") is None


def test_similar_skills_are_shown_apart_from_matched():
    """Mục chỉ khớp nhờ so nghĩa là "gần giống" ở phần hiển thị; matched_skills (xếp hạng, eval) giữ nguyên."""
    from agent.chat import facts_text
    from agent.explain import explain_job
    from agent.hr_reasoning import explain_facts, template_explain

    class M:
        def match(self, skills, phrases, text, emb=None):
            ev = {"Excel": "nguyên văn trong CV", "Payroll processing": "≈ Invoice processing (0.74)", "Lead generation": "≈ Sales (0.73)"}
            return {"matched": [(s, ev[s]) for s in skills if s in ev], "missing": [s for s in skills if s not in ev], "text_only": []}

    cv = {"title": "Accountant", "skills": ["Excel"], "years_experience": 3}
    r = explain_job({"job_id": "1", "title": "Kế toán"}, cv, "Excel. Generated 40 leads per month. Processed invoices.", M(),
                    job_skills=["Excel", "Payroll processing", "Lead generation", "SAP"])
    assert r["matched_skills"] == ["Excel", "Payroll processing", "Lead generation"]  # không đổi
    assert r["similar_skills"] == [["Payroll processing", "Invoice processing"]]  # "Generated ... leads" có chữ trong CV: không phải gần giống
    f = explain_facts(cv, {"title": "Kế toán"}, r["match_evidence"], r["missing_skills"], r["similar_skills"])
    assert [s for s, _ in f["matched"]] == ["Excel", "Lead generation"]
    t = template_explain(f)
    assert "đáp ứng 2 yêu cầu" in t and 'Gần giống, cần xem lại: Payroll processing (CV ghi "Invoice processing")' in t
    facts = facts_text({"cv": cv, "jobs": [{"name": "Kế toán", **r}]})
    assert "CV đáp ứng 2 yêu cầu kỹ năng. Đã có: Excel, Lead generation." in facts and "không tính là đã có" in facts


def test_cv_section_cites_heading_above_evidence():
    from agent.explain import cv_section

    cv = "Nguyễn Văn An\nKinh nghiệm làm việc\n2020-2024 Kế toán, lập báo cáo tài chính tháng\nKỹ năng\nExcel, SAP"
    assert cv_section("lập báo cáo tài chính", cv) == "Kinh nghiệm làm việc"
    assert cv_section("SAP", cv) == "Kỹ năng"
    assert cv_section("Nguyễn Văn An", cv) is None  # phía trên không có tiêu đề
    assert cv_section("Python", cv) is None
    # Resume.csv: tiêu đề mục tách bằng >= 3 dấu cách, không xuống dòng
    assert cv_section("QuickBooks", "ACCOUNTANT   Summary   Detail oriented   Skills   QuickBooks, Excel") == "Skills"


def test_evidence_cites_page_for_multi_page_pdf_text():
    from agent.explain import _at, cv_page

    cv = "An\nKinh nghiệm\nKế toán tổng hợp\f\nKỹ năng\nExcel, SAP"
    assert cv_page("SAP", cv) == 2 and cv_page("Kế toán tổng hợp", cv) == 1
    assert _at("SAP", cv) == " (mục Kỹ năng, trang 2)"
    assert cv_page("SAP", cv.replace("\f", "")) is None  # CV một trang / DOCX: không ghi trang


def test_template_explain_count_matches_listed_items():
    """Câu mẫu ghi "đáp ứng 5" thì phải kể đủ hoặc nói rõ còn bao nhiêu mục (lỗi thấy trên giao diện 2026-11-12)."""
    from agent.hr_reasoning import template_explain

    f = {"job_title": "Kế toán", "matched": [[s, "nguyên văn trong CV"] for s in "ABCDE"], "similar": [],
         "missing": list("WXYZQ"), "cv_years": None, "job_level": ""}
    t = template_explain(f)
    assert "Bạn đáp ứng 5 yêu cầu" in t and "A, B, C, D và 1 mục khác." in t
    assert "Chưa thấy trong CV: W, X, Y, Z và 1 mục khác." in t
    f["matched"] = f["matched"][:2]
    assert "gồm A, B." in template_explain(f)