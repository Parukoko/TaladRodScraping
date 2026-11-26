import logging
import random
import time
import hashlib
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from taladrod.config import CACHE_DIR

logger = logging.getLogger(__name__)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:160.0) Gecko/20100101 Firefox/160.0"


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "th,en;q=0.9"})
    retry = Retry(total=5, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s

def fetch(session: requests.Session, url: str, cache_dir: Path | None = CACHE_DIR) -> str:
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{hashlib.sha1(url.encode()).hexdigest()}.html"
        if cache_file.exists():
            logger.debug("Loading from cache: %s", cache_file)
            return cache_file.read_text(encoding="utf-8")

    logger.info("Fetching URL: %s", url)
    response = session.get(url, timeout=10)
    response.raise_for_status()
    response.encoding = "utf-8"
    html = response.text

    if cache_dir:
        cache_file.write_text(html, encoding="utf-8")
        logger.debug("Saved to cache: %s", cache_file)

    time.sleep(random.uniform(1, 3))  # Random delay to avoid rate limiting
    return html

def download(session: requests.Session, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        logger.debug("Skip existing %s", dest)
        return

    response = session.get(url, timeout=30)
    response.raise_for_status()

    ctype = response.headers.get("Content-Type", "")
    if not ctype.startswith("image/"):
        raise ValueError(f"Not an image ({ctype}): {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(response.content)
    tmp.rename(dest)
    logger.debug("Downloaded %s", dest)

    time.sleep(random.uniform(0.3, 1.0))
