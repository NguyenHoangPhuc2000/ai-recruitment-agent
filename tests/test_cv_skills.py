"""Luật đọc kỹ năng bổ trợ LLM (parsers/cv_skills.py)."""
import agent.graph.nodes  # noqa: F401  (sys.path)
from parsers.cv_parser import _SECTION_HEADINGS
from parsers.cv_skills import clean_skill, merge_skills, section_skills


def test_skill_blocks_found_anywhere_in_cv():
    cv = """WORK EXPERIENCE
Devops Engineer
Skill and Abilities:
Databases: MySQL, Oracle Database
Operating Systems: Windows, Linux
Responsibilities:
Worked closely with the development teams, Infosys
EDUCATION
Lovely University, Hyderabad
SKILLS
Jira (4 years), Splunk (Less than 1 year), React (Hooks, Context),
Docker
ADDITIONAL INFORMATION
Technical Skills
Programming Languages Python, TCL
LINKS
Pune, India"""
    got = section_skills(cv, _SECTION_HEADINGS)
    assert got == ["MySQL", "Oracle Database", "Windows", "Linux", "Jira", "Splunk", "React (Hooks, Context)", "Docker", "Python", "TCL"]


def test_vietnamese_section_and_prose_stops_block():
    cv = "KỸ NĂNG\nExcel, Kế toán tổng hợp\n• MISA\nKINH NGHIỆM LÀM VIỆC\nCông ty A, Hà Nội"
    assert section_skills(cv, _SECTION_HEADINGS) == ["Excel", "Kế toán tổng hợp", "MISA"]


def test_clean_skill_drops_headings_and_sentences():
    assert [clean_skill(s) for s in ["Database: Oracle", "➢ Java (2 years)", "Basic Perl (UNIX", "C#", "C++"]] == \
        ["Oracle", "Java", "Basic Perl (UNIX)", "C#", "C++"]
    assert not any(clean_skill(s) for s in ["Technical Skills", "ADDITIONAL INFORMATION", "Strengths", "2010",
                                            "A highly consistent and pragmatic approach to problem solving"])


def test_merge_keeps_llm_first_without_duplicates():
    assert merge_skills(["python", "Leadership"], "SKILLS\nPython, SQL", _SECTION_HEADINGS) == ["python", "Leadership", "SQL"]


def test_prose_line_skipped_but_long_brackets_kept():
    cv = ("SKILLS\nCloud & DevOps: AWS (EC2, S3, Lambda, ECS, RDS and more), Docker, Git\n"
          "Proven record leading overall direction of large construction sites, administration, completion, and budget")
    assert section_skills(cv, _SECTION_HEADINGS) == ["AWS (EC2, S3, Lambda, ECS, RDS and more)", "Docker", "Git"]


def test_vietnamese_phrases_not_cut_by_word_limit():
    assert clean_skill("▪ Quản lý dự án & làm việc nhóm") == "Quản lý dự án & làm việc nhóm"
    assert merge_skills(["▪ Lập kế hoạch & quản lý ngân sách"], "", _SECTION_HEADINGS) == ["Lập kế hoạch & quản lý ngân sách"]


def test_word_hyphenated_inside_brackets_rejoined():
    cv = "KỸ NĂNG MỀM\n▪ Tư duy phân tích dữ liệu (Data-\ndriven)\n▪ Đàm phán"
    want = ["Tư duy phân tích dữ liệu (Data-driven)", "Đàm phán"]
    assert section_skills(cv, _SECTION_HEADINGS) == want
    assert merge_skills(["▪ Tư duy phân tích dữ liệu (Data-", "driven)"], "", _SECTION_HEADINGS) == want[:1]


def test_skill_chips_side_by_side_in_pdf_stay_separate(tmp_path):
    from reportlab.pdfgen.canvas import Canvas

    from security.cv_guard import inspect_cv

    f = tmp_path / "chips.pdf"
    c = Canvas(str(f))
    c.drawString(60, 740, "SKILLS")
    for x, w, s in ((60, 90, "Facebook Ads"), (155, 80, "Google Ads"), (240, 40, "SEO")):
        c.roundRect(x, 700, w, 18, 6)
        c.drawString(x + 6, 705, s)
    c.drawString(60, 660, "Ran Facebook Ads Google Ads campaigns")
    c.save()
    text = inspect_cv(str(f)).clean_text
    assert "Facebook Ads, Google Ads, SEO" in text and "Ran Facebook Ads Google Ads campaigns" in text


def test_group_title_above_chips_is_not_a_skill(tmp_path):
    from reportlab.pdfgen.canvas import Canvas

    from security.cv_guard import inspect_cv

    f = tmp_path / "groups.pdf"
    c = Canvas(str(f))
    c.drawString(60, 760, "SKILLS")
    for y, title, chips in ((735, "Digital & Performance", ("SEO", "GA4")), (680, "Content & Creative", ("Copywriting", "Canva"))):
        c.drawString(60, y, title)
        for x, s in zip((60, 160), chips):
            c.roundRect(x, y - 27, 90, 18, 6)
            c.drawString(x + 6, y - 22, s)
    c.drawString(60, 630, "Docker & Kubernetes")
    c.save()
    text = inspect_cv(str(f)).clean_text
    want = ["SEO", "GA4", "Copywriting", "Canva", "Docker & Kubernetes"]
    assert merge_skills([], text, _SECTION_HEADINGS) == want
    assert merge_skills(["Digital & Performance", "SEO"], text, _SECTION_HEADINGS) == want   # LLM chép cả tên nhóm


def test_single_word_before_colon_stays_a_skill():
    assert merge_skills(["Java"], "SKILLS\nJava:\nSpring, Hibernate", _SECTION_HEADINGS) == ["Java", "Spring", "Hibernate"]
