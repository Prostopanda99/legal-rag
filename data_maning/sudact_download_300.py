import json
import os
import random
import re
import ssl
import time
from datetime import datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen


BASE_URL = "https://sudact.ru"
LIST_URL = "https://sudact.ru/practice/po-vosstanovleniyu-na-rabote/"
OUTPUT_DIR = Path("sudact_decisions_300")
TARGET_COUNT = 300
MAX_PAGES = 999

DELAY_MIN = 1.5
DELAY_MAX = 4.0
LONG_PAUSE_EVERY = 20
LONG_PAUSE_MIN = 10
LONG_PAUSE_MAX = 20

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Connection": "keep-alive",
    "Referer": "https://sudact.ru/",
    "DNT": "1",
    "Upgrade-Insecure-Requests": "1",
}
SSL_CONTEXT = ssl.create_default_context()

request_count = 0


def smart_delay(force_long=False):
    global request_count
    request_count += 1
    if force_long or request_count % LONG_PAUSE_EVERY == 0:
        delay = random.uniform(LONG_PAUSE_MIN, LONG_PAUSE_MAX)
    else:
        delay = random.triangular(DELAY_MIN, DELAY_MAX, DELAY_MIN + 0.8)
    time.sleep(delay)


def get_page(url, retries=4):
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers=HEADERS)
            with urlopen(request, timeout=35, context=SSL_CONTEXT) as response:
                return response.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            code = exc.code
            wait = 60 + random.uniform(10, 40) if code == 429 else 8 * attempt
            print(f"    HTTP {code}, попытка {attempt}/{retries}. Жду {wait:.0f}с")
            time.sleep(wait)
        except (URLError, TimeoutError, OSError) as exc:
            wait = 5 * attempt
            print(f"    Ошибка запроса, попытка {attempt}/{retries}: {exc}. Жду {wait}с")
            time.sleep(wait)
    return None


def download_file(url, path, retries=4):
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers=HEADERS)
            with urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
                content_type = response.headers.get("Content-Type", "").lower()
                if "html" in content_type:
                    print("    Сервер вернул HTML вместо DOCX")
                    return False
                tmp_path = path.with_suffix(path.suffix + ".part")
                with tmp_path.open("wb") as file:
                    while True:
                        chunk = response.read(8192)
                        if not chunk:
                            break
                        if chunk:
                            file.write(chunk)
                if tmp_path.stat().st_size < 1000:
                    tmp_path.unlink(missing_ok=True)
                    return False
                tmp_path.replace(path)
                return True
        except HTTPError as exc:
            code = exc.code
            wait = 60 + random.uniform(10, 40) if code == 429 else 8 * attempt
            print(f"    HTTP {code}, попытка {attempt}/{retries}. Жду {wait:.0f}с")
            time.sleep(wait)
        except (URLError, TimeoutError, OSError) as exc:
            wait = 5 * attempt
            print(f"    Ошибка скачивания, попытка {attempt}/{retries}: {exc}. Жду {wait}с")
            time.sleep(wait)
    return False


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.current_href = None
        self.current_text = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        attrs_dict = dict(attrs)
        href = attrs_dict.get("href")
        if href:
            self.current_href = href
            self.current_text = []

    def handle_data(self, data):
        if self.current_href:
            self.current_text.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self.current_href:
            text = unescape(" ".join(self.current_text))
            self.links.append((self.current_href, re.sub(r"\s+", " ", text).strip()))
            self.current_href = None
            self.current_text = []


def parse_list_page(html):
    parser = LinkParser()
    parser.feed(html)
    items = []
    seen = set()
    pattern = re.compile(r"/(?:regular|arbitral|vsrf|magistrate)/doc/(?!save/)[^/]+/?$")

    for href, title in parser.links:
        absolute = urljoin(BASE_URL, href)
        if not pattern.search(absolute):
            continue
        if absolute in seen:
            continue
        seen.add(absolute)

        items.append({"title": title, "url": absolute})

    return items


def doc_url_to_save_url(doc_url):
    return re.sub(r"/doc/([^/]+)/?$", r"/doc/save/\1/", doc_url)


def safe_filename(value):
    value = re.sub(r'[\\/*?:"<>|\r\n\t]+', "_", value)
    value = re.sub(r"\s+", " ", value).strip(". ")
    return value[:140] or "reshenie"


def existing_docx_count():
    return len([path for path in OUTPUT_DIR.glob("*.docx") if path.stat().st_size > 1000])


def collect_links():
    links_file = OUTPUT_DIR / "_spisok_ssylok.json"
    all_links = []
    seen_urls = set()

    if links_file.exists():
        all_links = json.loads(links_file.read_text(encoding="utf-8"))
        seen_urls = {item["url"] for item in all_links}
        print(f"Загружен старый список ссылок: {len(all_links)}")

    page_num = max(1, (len(all_links) // 10) + 1)
    while len(all_links) < TARGET_COUNT and page_num <= MAX_PAGES:
        url = LIST_URL if page_num == 1 else f"{LIST_URL}?page={page_num}"
        print(f"Страница {page_num}: {url}")

        html = get_page(url)
        if not html:
            print("  Не удалось загрузить страницу, сбор остановлен.")
            break

        new_items = [item for item in parse_list_page(html) if item["url"] not in seen_urls]
        if not new_items:
            print("  Новых ссылок нет, каталог закончился.")
            break

        for item in new_items:
            if len(all_links) >= TARGET_COUNT:
                break
            seen_urls.add(item["url"])
            all_links.append(item)

        links_file.write_text(json.dumps(all_links, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Добавлено: {len(new_items)} | Всего в списке: {len(all_links)}")
        page_num += 1
        smart_delay()

    return all_links[:TARGET_COUNT]


def download_links(all_links):
    ok = fail = skip = 0
    for index, item in enumerate(all_links, 1):
        if existing_docx_count() >= TARGET_COUNT:
            break

        filename = safe_filename(f"{index:04d}_{item['title'] or 'reshenie'}") + ".docx"
        path = OUTPUT_DIR / filename

        if path.exists() and path.stat().st_size > 1000:
            print(f"[{index:4}] Уже есть: {filename}")
            skip += 1
            continue

        print(f"[{index:4}] Скачиваю: {filename}")
        if download_file(doc_url_to_save_url(item["url"]), path):
            print(f"       OK: {path.stat().st_size / 1024:.0f} КБ")
            ok += 1
        else:
            print(f"       Ошибка: {item['url']}")
            path.unlink(missing_ok=True)
            fail += 1

        smart_delay()

    return ok, skip, fail


def main():
    print(f"Папка сохранения: {OUTPUT_DIR.resolve()}")
    print(f"Цель: {TARGET_COUNT} решений")
    links = collect_links()
    print(f"Собрано ссылок для скачивания: {len(links)}")
    ok, skip, fail = download_links(links)

    files = [path for path in OUTPUT_DIR.glob("*.docx") if path.stat().st_size > 1000]
    total_mb = sum(path.stat().st_size for path in files) / 1024 / 1024
    report = {
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target_count": TARGET_COUNT,
        "docx_files": len(files),
        "downloaded_now": ok,
        "skipped_existing": skip,
        "failed_now": fail,
        "total_mb": round(total_mb, 2),
        "output_dir": str(OUTPUT_DIR.resolve()),
    }
    (OUTPUT_DIR / "_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
