"""
sources.py
-----------
Nguồn job Việt Nam cho crawler. Chỉ dùng trang cho phép crawl (robots.txt) và trả HTML cho bot bình thường:

  itviec        : sitemap twinnings_jobs_desc_{en,vn}.xml -> trang job có JSON-LD schema.org JobPosting.
  vietnamworks  : API tìm việc công khai (tin mới trước; sitemap bị gỡ 2026-10-13) -> trang job (Next.js); dữ liệu job
                  nằm trong payload React Server Components (self.__next_f.push) của trang đó -> đọc bằng parse_rsc().
Đã thử và BỎ (kiểm tra 2026-10-13): TopCV, JobsGO trả Cloudflare challenge (HTTP 403) cho bot -> không vượt;
CareerViet không có sitemap (404).

Mỗi job chuẩn hoá về cùng dạng với job_postings (+ nguồn, url): xem make_job().
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional

from pathlib import Path

from crawler.http import Blocked, PoliteClient, html_to_text

LEVELS = ("Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive")


def level_from(text: str = "", years: Optional[float] = None) -> Optional[str]:
    """Cấp độ theo thang LinkedIn của job_postings.experience, từ nhãn cấp độ / chức danh của trang, rồi số năm."""
    t = (text or "").lower()
    rules = [(("non-manager", "experienced (non"), "Associate"),  # VietnamWorks "Experienced (non-manager)"
             (("intern", "thực tập", "student"), "Internship"),
             (("fresher", "entry", "mới tốt nghiệp", "junior"), "Entry level"),
             (("director", "giám đốc", "head of", "vp ", "vice president", "chief", "cto", "ceo", "cfo"), "Director"),
             (("manager", "trưởng phòng", "senior", "lead", "trưởng nhóm", "giám sát", "supervisor", "principal"), "Mid-Senior level"),
             (("experienced", "nhân viên", "staff", "middle"), "Associate")]
    for keys, level in rules:
        if any(k in t for k in keys):
            return level
    if years is not None:
        for bound, level in ((1, "Entry level"), (3, "Associate"), (10, "Mid-Senior level")):
            if years < bound:
                return level
        return "Director"
    return None


_VI_CHARS = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)


def detect_lang(text: str) -> str:
    """"vi" nếu >= 3% chữ cái là chữ có dấu tiếng Việt, ngược lại "en" (JD tiếng Việt có dấu dày đặc)."""
    letters = sum(c.isalpha() for c in text or "")
    return "vi" if letters and len(_VI_CHARS.findall(text)) / letters >= 0.03 else "en"


def make_job(source: str, sid: str, url: str, title: str, company: str, description: str, *,
             experience: Optional[str] = None, location: str = "", salary: str = "", skills: Optional[List[str]] = None,
             date_posted: str = "", raw_level: str = "") -> Dict:
    return {"job_id": f"{source}-{sid}", "source": source, "url": url, "title": title.strip(), "company": company.strip(),
            "experience": experience, "location": location, "salary": salary, "skills": skills or [],
            "date_posted": date_posted, "raw_level": raw_level, "description": description.strip(),
            "lang": detect_lang(f"{title} {description}"),
            "crawled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "crawl"


def sitemap_urls(client: PoliteClient, url: str, cache_name: str = "") -> List[str]:
    """URL trong sitemap. Lấy được thì lưu bản sao (data/crawl/<cache_name>); sitemap trực tuyến lỗi (vd VietnamWorks
    gỡ sitemap ngày 2026-10-13, trả 404 dù trang job vẫn 200) thì dùng bản đã lưu lần trước."""
    cache = CACHE_DIR / cache_name if cache_name else None
    try:
        xml = client.get(url)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(xml, encoding="utf-8")
    except Blocked:
        raise
    except Exception as e:
        if not (cache and cache.exists()):
            raise
        print(f"  sitemap {url} lỗi ({type(e).__name__}) -> dùng bản đã lưu {cache.name}", flush=True)
        xml = cache.read_text(encoding="utf-8")
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)


# --------------------------------------------------------------------------
# ITviec — JSON-LD JobPosting
# --------------------------------------------------------------------------
class ITviec:
    name = "itviec"
    sitemaps = ("https://itviec.com/twinnings_jobs_desc_en.xml",)

    def job_urls(self, client: PoliteClient) -> List[str]:
        urls: List[str] = []
        for sm in self.sitemaps:
            urls += [u for u in sitemap_urls(client, sm, "itviec_sitemap_jobs.xml") if "/it-jobs/" in u]
        return list(dict.fromkeys(urls))

    @staticmethod
    def parse(html: str, url: str) -> Optional[Dict]:
        for m in re.finditer(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', html, re.S):
            try:
                d = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if not isinstance(d, dict) or d.get("@type") != "JobPosting":
                continue
            org = d.get("hiringOrganization") or {}
            locs = d.get("jobLocation") or []
            locs = locs if isinstance(locs, list) else [locs]
            location = "; ".join(", ".join(x for x in ((l.get("address") or {}).get("addressLocality"),
                                                       (l.get("address") or {}).get("addressRegion")) if x) for l in locs)
            sal = ((d.get("baseSalary") or {}).get("value") or {}).get("value")
            # ITviec gắn cả thẻ tuyển dụng ("Fresher Accepted") vào skills -> bỏ
            skills = [s.strip() for s in str(d.get("skills") or "").split(",")
                      if s.strip() and "accepted" not in s.lower()]
            title = d.get("title") or ""
            exp_req = d.get("experienceRequirements")
            months = exp_req.get("monthsOfExperience") if isinstance(exp_req, dict) else None
            return make_job("itviec", url.rstrip("/").rsplit("/", 1)[-1], url, title, org.get("name") or "",
                            html_to_text(d.get("description")),
                            experience=level_from(title, months / 12 if months else None),
                            location=location, salary=str(sal or ""), skills=skills,
                            date_posted=d.get("datePosted") or "", raw_level=json.dumps(exp_req, ensure_ascii=False))
        return None


# --------------------------------------------------------------------------
# VietnamWorks — payload React Server Components
# --------------------------------------------------------------------------
def parse_rsc(html: str) -> Dict[str, object]:
    """Payload RSC (self.__next_f.push([1, "..."])) -> {id: giá trị}. Dòng "id:T<len hex>,<văn bản>" là văn bản
    (không kết thúc bằng xuống dòng), dòng "id:<json>\\n" là JSON."""
    flight = "".join(json.loads(m.group(1)) for m in
                     re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', html))
    data = flight.encode("utf-8")
    rows: Dict[str, object] = {}
    i, n = 0, len(data)
    while i < n:
        colon = data.find(b":", i)
        if colon < 0:
            break
        rid = data[i:colon].decode("utf-8", "ignore").strip()
        if data[colon + 1:colon + 2] == b"T":
            comma = data.find(b",", colon)
            size = int(data[colon + 2:comma], 16)
            rows[rid] = data[comma + 1:comma + 1 + size].decode("utf-8", "ignore")
            i = comma + 1 + size
        else:
            nl = data.find(b"\n", colon)
            nl = n if nl < 0 else nl
            raw = data[colon + 1:nl].decode("utf-8", "ignore")
            try:
                rows[rid] = json.loads(raw)
            except json.JSONDecodeError:
                rows[rid] = raw
            i = nl + 1
    return rows


def resolve(value, rows: Dict[str, object], depth: int = 0):
    """Thay tham chiếu "$<id>" bằng giá trị thật (đệ quy, giới hạn độ sâu)."""
    if depth > 6:
        return value
    if isinstance(value, str) and re.fullmatch(r"\$[0-9a-f]+", value):
        return resolve(rows.get(value[1:]), rows, depth + 1)
    if isinstance(value, list):
        return [resolve(v, rows, depth + 1) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, rows, depth + 1) for k, v in value.items()}
    return value


class VietnamWorks:
    name = "vietnamworks"
    # Sitemap đã bị gỡ (kiểm 2026-10-15: /sitemap/jobs.xml và /sitemap/sitemap.xml trong robots.txt đều 404).
    # Danh sách job lấy từ API tìm việc công khai mà trang /viec-lam gọi cho khách chưa đăng nhập (host không có
    # robots.txt), xếp tin mới duyệt trước; trang chi tiết job vẫn đọc như cũ.
    search_url = "https://ms.vietnamworks.com/job-search/v1.0/search"
    sitemap_cache = CACHE_DIR / "vietnamworks_sitemap_jobs.xml"

    def job_urls(self, client: PoliteClient) -> Iterator[str]:
        """Từng trang 100 job (tối đa API cho; lấy dần: crawl dừng khi đủ limit). API chỉ trả 99 trang ~ 9.900 tin mới nhất. API lỗi ngay trang đầu ->
        dùng bản sitemap đã lưu (tin cũ)."""
        page = 0
        try:
            while True:
                d = client.post_json(self.search_url, {
                    "userId": 0, "query": "", "filter": [], "ranges": [], "hitsPerPage": 100, "page": page,
                    "order": [{"field": "approvedOn", "value": "desc"}], "retrieveFields": ["jobId", "jobUrl", "alias"]})
                data = d.get("data") or []
                # jobUrl chỉ được điền khi lấy kèm "alias" (thiếu -> mọi jobUrl rỗng, crawler lật trang mãi không ra job)
                urls = [x.get("jobUrl") or (f"https://www.vietnamworks.com/{x['alias']}-{x['jobId']}-jv" if x.get("alias") else "")
                        for x in data]
                if data and not any(urls):
                    raise RuntimeError("API tìm việc không trả jobUrl/alias — định dạng đã đổi")
                yield from (u for u in urls if u)
                page += 1
                if not data or page >= int((d.get("meta") or {}).get("nbPages") or 0):
                    return
        except Blocked:
            raise
        except Exception as e:
            if page or not self.sitemap_cache.exists():
                raise
            print(f"  API tìm việc lỗi ({type(e).__name__}: {e}) -> dùng sitemap đã lưu (tin cũ)", flush=True)
            yield from (u for u in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", self.sitemap_cache.read_text(encoding="utf-8"))
                        if u.endswith("-jv"))

    @staticmethod
    def parse(html: str, url: str) -> Optional[Dict]:
        rows = parse_rsc(html)
        job = next((v for v in rows.values() if isinstance(v, dict) and "jobTitle" in v and "jobId" in v), None)
        if job is None:
            return None
        job = resolve(job, rows)
        desc = html_to_text(job.get("jobDescription") if isinstance(job.get("jobDescription"), str) else "")
        req = html_to_text(job.get("jobRequirement") if isinstance(job.get("jobRequirement"), str) else "")
        skills = [s.get("skillName") for s in job.get("skills") or [] if isinstance(s, dict) and s.get("skillName")]
        locs = [l.get("cityNameVI") or l.get("cityName") or l.get("address") for l in job.get("workingLocations") or []
                if isinstance(l, dict)]
        years = job.get("yearsOfExperience")
        text = desc + ("\n\nYêu cầu công việc:\n" + req if req else "")
        return make_job("vietnamworks", str(job["jobId"]), url, job.get("jobTitle") or "", job.get("companyName") or "", text,
                        experience=level_from(str(job.get("jobLevel") or ""), years if isinstance(years, (int, float)) and years > 0 else None),
                        location="; ".join(x for x in locs if x), salary=str(job.get("prettySalary") or ""), skills=skills,
                        date_posted=str(job.get("approvedOn") or "")[:10], raw_level=str(job.get("jobLevel") or ""))


SOURCES = {s.name: s for s in (ITviec(), VietnamWorks())}


def crawl(source, client: PoliteClient, limit: int, skip_ids: set) -> Iterator[Dict]:
    """Lần lượt lấy tối đa `limit` job MỚI (bỏ job_id đã có) của 1 nguồn. Bị chặn -> crawler.http.Blocked."""
    got = 0
    for url in source.job_urls(client):
        if got >= limit:
            break
        sid = url.rstrip("/").rsplit("/", 1)[-1]
        if source.name == "vietnamworks":
            sid = sid.rsplit("-", 2)[-2] if sid.endswith(("-jv", "-jd")) else sid  # trang web giờ link "-jd"
        if f"{source.name}-{sid}" in skip_ids:
            continue
        job = source.parse(client.get(url), url)
        if job and len(job["description"]) >= 100:
            got += 1
            yield job
