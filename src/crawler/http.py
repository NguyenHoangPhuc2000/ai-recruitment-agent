"""
http.py
--------
HTTP "lịch sự" cho crawler: tôn trọng robots.txt (kể cả Crawl-delay), giãn cách tối thiểu giữa 2 request tới cùng
host, thử lại khi lỗi mạng / 5xx, và DỪNG nguồn khi bị chặn (403 / 429 / trang challenge chống bot). Không giả lập
trình duyệt, không vượt captcha / Cloudflare: trang nào chặn bot thì bỏ trang đó.
"""

from __future__ import annotations

import time
import urllib.robotparser
from typing import Dict, Optional
from urllib.parse import urlsplit

import requests

USER_AGENT = "FA26AI45-CVMatching-Research/1.0 (student capstone project; job recommendation research)"
MIN_DELAY_S = 3.0          # giãn cách tối thiểu giữa 2 request tới cùng 1 host
TIMEOUT_S = 30
_CHALLENGE_MARKERS = ("cf-chl", "challenge-platform/h/", "Just a moment...", "captcha")


class Blocked(RuntimeError):
    """Trang chặn crawler (403/429/challenge) hoặc robots.txt không cho phép -> dừng nguồn này."""


class PoliteClient:
    def __init__(self, min_delay: float = MIN_DELAY_S):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "vi,en;q=0.8"})
        self.min_delay = min_delay
        self._robots: Dict[str, urllib.robotparser.RobotFileParser] = {}
        self._last: Dict[str, float] = {}
        self.n_requests = 0

    def _robot(self, url: str) -> urllib.robotparser.RobotFileParser:
        parts = urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.session.get(f"{host}/robots.txt", timeout=TIMEOUT_S)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])  # không đọc được robots.txt -> coi như không có giới hạn đặc biệt
            self._robots[host] = rp
        return self._robots[host]

    def _wait(self, url: str) -> None:
        host = urlsplit(url).netloc
        delay = max(self.min_delay, float(self._robot(url).crawl_delay(USER_AGENT) or 0))
        gap = time.monotonic() - self._last.get(host, 0.0)
        if gap < delay:
            time.sleep(delay - gap)
        self._last[host] = time.monotonic()

    def get(self, url: str, retries: int = 2) -> str:
        if not self._robot(url).can_fetch(USER_AGENT, url):
            raise Blocked(f"robots.txt không cho phép: {url}")
        for attempt in range(retries + 1):
            self._wait(url)
            self.n_requests += 1
            try:
                r = self.session.get(url, timeout=TIMEOUT_S)
            except requests.RequestException as e:
                if attempt == retries:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code in (403, 429):
                raise Blocked(f"HTTP {r.status_code} tại {url} — trang chặn crawler, dừng nguồn")
            if r.status_code >= 500 and attempt < retries:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            text = r.text
            if any(m in text[:5000] for m in _CHALLENGE_MARKERS) and "JobPosting" not in text:
                raise Blocked(f"Trang challenge chống bot tại {url} — dừng nguồn")
            return text
        raise RuntimeError("unreachable")

    def post_json(self, url: str, body: Dict, retries: int = 2) -> Dict:
        """POST JSON (API tìm việc công khai mà chính trang web gọi), cùng robots / giãn cách / thử lại / dừng khi bị chặn
        như get."""
        if not self._robot(url).can_fetch(USER_AGENT, url):
            raise Blocked(f"robots.txt không cho phép: {url}")
        for attempt in range(retries + 1):
            self._wait(url)
            self.n_requests += 1
            try:
                r = self.session.post(url, json=body, timeout=(10, 20))
            except requests.RequestException:
                if attempt == retries:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code in (403, 429):
                raise Blocked(f"HTTP {r.status_code} tại {url} — trang chặn crawler, dừng nguồn")
            if r.status_code >= 500 and attempt < retries:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("unreachable")


def html_to_text(html: Optional[str]) -> str:
    """HTML mô tả job -> văn bản, giữ xuống dòng giữa các khối."""
    if not html:
        return ""
    from bs4 import BeautifulSoup

    text = BeautifulSoup(html, "html.parser").get_text("\n")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)
