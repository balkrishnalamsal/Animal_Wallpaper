#!/usr/bin/env python3
"""Download all wallpapers from a webpage into a local category folder.

Category folders are created alongside existing local folders (such as
"4k pc wallpapers") using lowercase space-separated category names derived
from the page heading (for example, "hd motorcycle wallpapers").
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import quote, unquote, urljoin, urlparse

from bs4 import BeautifulSoup
from curl_cffi import requests as cf_requests


DEFAULT_WORKERS = 4
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
DEFAULT_RAW_BASE_URL = "https://raw.githubusercontent.com/Bhankumari/DesktopWallpaperReal/main"
ACRONYM_WORDS = {"hd", "4k", "8k", "pc", "ii", "iii", "iv", "ui", "3d", "ai", "tv", "gta"}
MINOR_WORDS = {"of", "and", "or", "in", "on", "the", "a", "an", "for", "to", "with"}

_thread_local = threading.local()


@dataclass(frozen=True)
class WallpaperItem:
    """Represents a single wallpaper discovered on a page."""

    item_id: str
    primary_url: str
    fallback_url: Optional[str] = None
    filename_hint: Optional[str] = None


def get_session() -> cf_requests.Session:
    """Return a thread-local curl_cffi session impersonating Chrome."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = cf_requests.Session(impersonate="chrome")
        _thread_local.session = session
    return session


def sanitize_folder_name(name: str) -> str:
    """Normalize a category title to match local folder naming conventions."""
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned or "downloaded wallpapers"


def derive_category_name(soup: BeautifulSoup, page_url: str) -> str:
    """Derive a lowercase category folder name from the page heading or URL."""
    h1 = soup.find("h1")
    if h1:
        text = h1.get_text(" ", strip=True)
        if text:
            return sanitize_folder_name(text)

    if soup.title and soup.title.string:
        raw_title = soup.title.string.strip()
        primary_part = re.split(r"\s+[-|–—]\s+", raw_title, maxsplit=1)[0]
        if primary_part:
            return sanitize_folder_name(primary_part)

    slug = unquote(urlparse(page_url).path).strip("/").split("/")[-1]
    slug_words = re.sub(r"[-_]+", " ", slug).strip()
    if slug_words:
        if "wallpaper" not in slug_words.lower():
            slug_words = f"{slug_words} wallpapers"
        return sanitize_folder_name(slug_words)

    return "downloaded wallpapers"


def detect_image_extension(data: bytes) -> Optional[str]:
    """Inspect image magic bytes and return a canonical extension, or None."""
    if len(data) < 12:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"BM"):
        return ".bmp"
    return None


def parse_content_disposition_filename(header_value: Optional[str]) -> Optional[str]:
    """Extract a safe basename from a Content-Disposition header."""
    if not header_value:
        return None
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', header_value, re.IGNORECASE)
    if not match:
        return None
    candidate = os.path.basename(unquote(match.group(1)).strip())
    return candidate or None


def build_safe_filename(
    item: WallpaperItem,
    detected_ext: str,
    cd_filename: Optional[str],
) -> str:
    """Choose a clean, filesystem-safe filename for a downloaded wallpaper."""
    raw_name = cd_filename or item.filename_hint or f"{item.item_id}{detected_ext}"
    raw_name = os.path.basename(raw_name.strip())
    raw_name = re.sub(r'[\\/:*?"<>|]+', "_", raw_name)
    stem, ext = os.path.splitext(raw_name)
    if not stem:
        stem = item.item_id
    if ext.lower() not in IMAGE_EXTENSIONS:
        ext = detected_ext
    return f"{stem}{ext.lower()}"


def extract_wallpaperaccess_items(soup: BeautifulSoup, page_url: str) -> List[WallpaperItem]:
    """Extract wallpaper items from WallpaperAccess-style gallery markup."""
    items: List[WallpaperItem] = []
    seen_ids: Set[str] = set()

    for block in soup.select("div.flexbox_item[data-fullimg]"):
        full_path = (block.get("data-fullimg") or "").strip()
        if not full_path:
            continue

        item_id = (block.get("id") or "").strip()
        if not item_id:
            item_id = Path(urlparse(full_path).path).stem

        if not item_id or item_id in seen_ids:
            continue
        seen_ids.add(item_id)

        download_path = (block.get("data-download") or "").strip()
        if not download_path:
            dl_link = block.select_one('a.download_button[href], a[href*="/download/"]')
            if dl_link:
                download_path = (dl_link.get("href") or "").strip()

        full_url = urljoin(page_url, full_path)
        primary_url = urljoin(page_url, download_path) if download_path else full_url
        fallback_url = full_url if primary_url != full_url else None
        filename_hint = Path(urlparse(full_path).path).name or None

        items.append(
            WallpaperItem(
                item_id=item_id,
                primary_url=primary_url,
                fallback_url=fallback_url,
                filename_hint=filename_hint,
            )
        )

    if items:
        return items

    # Secondary fallback if card wrappers change but /full/ images remain.
    for img in soup.select('img[data-src*="/full/"], img[src*="/full/"]'):
        src = (img.get("data-src") or img.get("src") or "").strip()
        if not src:
            continue
        full_url = urljoin(page_url, src)
        item_id = (img.get("data-id") or Path(urlparse(full_url).path).stem).strip()
        if not item_id or item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        items.append(
            WallpaperItem(
                item_id=item_id,
                primary_url=full_url,
                filename_hint=Path(urlparse(full_url).path).name or None,
            )
        )

    return items


def extract_generic_items(soup: BeautifulSoup, page_url: str) -> List[WallpaperItem]:
    """Fallback extractor for non-WallpaperAccess wallpaper pages."""
    items: List[WallpaperItem] = []
    seen_urls: Set[str] = set()
    skip_tokens = ("logo", "icon", "favicon", "avatar", "sprite", "badge", "ads")

    def add_candidate(raw_url: str) -> None:
        abs_url = urljoin(page_url, raw_url.strip())
        parsed = urlparse(abs_url)
        if parsed.scheme not in ("http", "https") or abs_url in seen_urls:
            return
        lower_path = parsed.path.lower()
        if any(token in lower_path for token in skip_tokens):
            return
        ext = Path(lower_path).suffix
        if ext not in IMAGE_EXTENSIONS:
            return
        seen_urls.add(abs_url)
        stem = Path(parsed.path).stem or str(len(items) + 1)
        items.append(
            WallpaperItem(
                item_id=stem,
                primary_url=abs_url,
                filename_hint=Path(parsed.path).name,
            )
        )

    for anchor in soup.select("a[href]"):
        add_candidate(anchor.get("href") or "")

    for img in soup.select("img"):
        for attr in ("data-full", "data-original", "data-src", "src"):
            val = img.get(attr)
            if val:
                add_candidate(val)

    return items


def find_existing_files(output_dir: Path) -> Dict[str, Path]:
    """Map existing file stems in output_dir to their paths for fast skip checks."""
    existing: Dict[str, Path] = {}
    if not output_dir.exists():
        return existing
    for entry in output_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            # Handle both "4438.jpg" and "4438.jpg.jpeg" stems.
            stem = entry.name.split(".", 1)[0]
            existing[stem] = entry
            existing[entry.stem] = entry
    return existing


def fetch_image_bytes(
    url: str,
    referer: str,
    prefer_original_format: bool,
) -> Tuple[bytes, Optional[str]]:
    """Fetch image bytes with retries and validate image headers."""
    session = get_session()
    headers = {"Referer": referer}
    if prefer_original_format:
        headers["Accept"] = "image/jpeg,image/png,image/*;q=0.8,*/*;q=0.5"

    last_error: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                raise ValueError(f"HTTP {resp.status_code}")

            data = resp.content
            detected_ext = detect_image_extension(data)
            if detected_ext is None:
                content_type = resp.headers.get("Content-Type", "unknown")
                raise ValueError(f"Response is not a valid image ({content_type})")

            cd_name = parse_content_disposition_filename(resp.headers.get("Content-Disposition"))
            return data, cd_name
        except Exception as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(0.8 * (2 ** (attempt - 1)))

    raise RuntimeError(f"Failed fetching {url}: {last_error}")


def download_single_item(
    item: WallpaperItem,
    page_url: str,
    output_dir: Path,
    existing_stems: Dict[str, Path],
    overwrite: bool,
) -> Tuple[str, str, int]:
    """Download a single wallpaper item and return (status, filename, byte_count)."""
    if not overwrite and item.item_id in existing_stems:
        existing_path = existing_stems[item.item_id]
        return "skipped", existing_path.name, 0

    urls_to_try = [(item.primary_url, False)]
    if item.fallback_url:
        urls_to_try.append((item.fallback_url, True))

    last_exc: Optional[Exception] = None
    for url, prefer_orig in urls_to_try:
        try:
            data, cd_name = fetch_image_bytes(url, page_url, prefer_orig)
            detected_ext = detect_image_extension(data)
            if detected_ext is None:
                continue
            filename = build_safe_filename(item, detected_ext, cd_name)
            target_path = output_dir / filename
            if not overwrite and target_path.exists():
                return "skipped", filename, 0

            tmp_path = output_dir / f".{filename}.part"
            tmp_path.write_bytes(data)
            tmp_path.replace(target_path)
            return "downloaded", filename, len(data)
        except Exception as exc:
            last_exc = exc

    raise RuntimeError(str(last_exc or "Unknown download error"))


def fetch_page_html(page_url: str) -> str:
    """Fetch the target webpage HTML using browser TLS impersonation."""
    session = get_session()
    last_error: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(page_url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                return resp.text
            last_error = RuntimeError(f"HTTP {resp.status_code} for {page_url}")
            if resp.status_code not in (429, 500, 502, 503, 504):
                break
        except Exception as exc:
            last_error = exc
        if attempt < MAX_RETRIES:
            time.sleep(0.8 * (2 ** (attempt - 1)))
    raise RuntimeError(f"Could not fetch webpage: {last_error}")


def download_page(
    page_url: str,
    base_output_dir: Path,
    category_override: Optional[str] = None,
    workers: int = DEFAULT_WORKERS,
    overwrite: bool = False,
) -> Tuple[Path, int, int, int]:
    """Download all wallpapers from page_url into its category directory."""
    print(f"\nFetching page: {page_url}")
    html = fetch_page_html(page_url)
    soup = BeautifulSoup(html, "html.parser")

    category_name = (
        sanitize_folder_name(category_override)
        if category_override
        else derive_category_name(soup, page_url)
    )
    output_dir = base_output_dir / category_name
    output_dir.mkdir(parents=True, exist_ok=True)

    items = extract_wallpaperaccess_items(soup, page_url)
    if not items:
        items = extract_generic_items(soup, page_url)

    if not items:
        print(f"No wallpapers found on {page_url}")
        return output_dir, 0, 0, 0

    print(f"Category folder : {output_dir}")
    print(f"Wallpapers found: {len(items)}")

    existing_stems = find_existing_files(output_dir)
    downloaded = 0
    skipped = 0
    failed = 0
    total = len(items)
    completed = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        future_map = {
            executor.submit(
                download_single_item,
                item,
                page_url,
                output_dir,
                existing_stems,
                overwrite,
            ): item
            for item in items
        }

        for future in as_completed(future_map):
            completed += 1
            item = future_map[future]
            try:
                status, filename, byte_count = future.result()
                if status == "downloaded":
                    downloaded += 1
                    size_kb = byte_count / 1024
                    print(f"[{completed}/{total}] Downloaded {filename} ({size_kb:.1f} KB)")
                else:
                    skipped += 1
                    print(f"[{completed}/{total}] Skipped    {filename} (already exists)")
            except Exception as exc:
                failed += 1
                print(f"[{completed}/{total}] Failed     {item.item_id}: {exc}")

    print(
        f"Done! Downloaded: {downloaded}, Skipped: {skipped}, Failed: {failed} -> {output_dir}"
    )
    return output_dir, downloaded, skipped, failed


def normalize_url(raw_url: str) -> str:
    """Ensure the user-supplied URL includes an HTTP/HTTPS scheme."""
    url = raw_url.strip()
    if url and not urlparse(url).scheme:
        url = f"https://{url}"
    return url


def dedupe_urls(urls: List[str]) -> List[str]:
    """Deduplicate URLs while preserving their original order."""
    seen: Set[str] = set()
    unique: List[str] = []
    for url in urls:
        if url and url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def load_urls_from_file(file_path: Path) -> List[str]:
    """Read wallpaper page URLs from a text file, skipping blanks and # comments."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Links file not found: {file_path}")

    urls: List[str] = []
    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for token in line.split():
            urls.append(normalize_url(token))
    return dedupe_urls(urls)


def find_default_links_file() -> Optional[Path]:
    """Locate links.txt or link.txt in the script directory or working directory."""
    search_dirs = [Path(__file__).resolve().parent]
    cwd = Path.cwd()
    if cwd != search_dirs[0]:
        search_dirs.append(cwd)

    for directory in search_dirs:
        for filename in ("links.txt", "link.txt"):
            candidate = directory / filename
            if candidate.is_file():
                return candidate
    return None


def detect_github_raw_base(repo_dir: Path) -> str:
    """Detect raw.githubusercontent.com base URL from git origin and branch."""
    try:
        remote_url = subprocess.check_output(
            ["git", "-C", str(repo_dir), "remote", "get-url", "origin"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_dir), "branch", "--show-current"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip() or "main"
    except Exception:
        return DEFAULT_RAW_BASE_URL

    match = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", remote_url)
    if not match:
        return DEFAULT_RAW_BASE_URL
    owner, repo = match.group(1), match.group(2)
    return f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}"


def format_category_display_name(folder_name: str) -> str:
    """Convert a lowercase folder name into a clean JSON category title."""
    words = folder_name.strip().split()
    formatted: List[str] = []
    for idx, word in enumerate(words):
        lower = word.lower()
        if lower in ACRONYM_WORDS:
            formatted.append(lower.upper())
        elif idx > 0 and lower in MINOR_WORDS:
            formatted.append(lower)
        else:
            formatted.append(lower.capitalize())
    return " ".join(formatted) or folder_name


def natural_sort_key(filename: str) -> Tuple[int, object]:
    """Sort numeric stems numerically and non-numeric names alphabetically."""
    stem = filename.split(".", 1)[0]
    if stem.isdigit():
        return (0, int(stem))
    return (1, filename.lower())


def sync_wallpaper_json(
    base_output_dir: Path,
    json_path: Optional[Path] = None,
    raw_base_url: Optional[str] = None,
) -> Tuple[Path, int, int]:
    """Scan local category folders and update wallpaper.json with raw GitHub links."""
    target_json = json_path or (base_output_dir / "wallpaper.json")
    raw_base = (raw_base_url or detect_github_raw_base(base_output_dir)).rstrip("/")

    data: Dict[str, List[Dict[str, str]]] = {}
    if target_json.is_file():
        try:
            loaded = json.loads(target_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception as exc:
            raise RuntimeError(f"Could not parse existing {target_json}: {exc}")

    existing_key_map = {k.lower(): k for k in data.keys()}
    categories_updated = 0
    total_images = 0

    category_dirs = sorted(
        (
            d
            for d in base_output_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name != "__pycache__"
        ),
        key=lambda p: p.name.lower(),
    )

    for folder in category_dirs:
        images = sorted(
            (
                f
                for f in folder.iterdir()
                if f.is_file()
                and not f.name.startswith(".")
                and f.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda p: natural_sort_key(p.name),
        )
        if not images:
            continue

        display_name = format_category_display_name(folder.name)
        json_key = (
            existing_key_map.get(folder.name.lower())
            or existing_key_map.get(display_name.lower())
            or display_name
        )
        existing_key_map[json_key.lower()] = json_key

        entries = data.setdefault(json_key, [])
        seen_urls = {
            entry.get("image")
            for entry in entries
            if isinstance(entry, dict) and entry.get("image")
        }

        encoded_folder = quote(folder.name, safe="")
        for img in images:
            raw_url = f"{raw_base}/{encoded_folder}/{quote(img.name, safe='')}"
            if raw_url not in seen_urls:
                entries.append({"image": raw_url})
                seen_urls.add(raw_url)
            total_images += 1

        categories_updated += 1

    target_json.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
    return target_json, categories_updated, total_images


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    default_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Download all wallpapers from webpage URL(s) or a links file into local category folders."
    )
    parser.add_argument(
        "urls",
        nargs="*",
        help="Wallpaper webpage URLs or .txt file paths (defaults to links.txt / link.txt if present).",
    )
    parser.add_argument(
        "-f",
        "--file",
        dest="links_file",
        type=Path,
        help="Path to a text file containing wallpaper page URLs (one per line).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_root,
        help=f"Base folder where category folders are created (default: {default_root}).",
    )
    parser.add_argument(
        "-c",
        "--category",
        help="Optional custom category folder name (applies when downloading one URL).",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Concurrent download threads (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download and overwrite files that already exist.",
    )
    parser.add_argument(
        "--sync-json",
        action="store_true",
        help="Update wallpaper.json from existing local category folders without downloading.",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Skip updating wallpaper.json after downloading.",
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        help="Optional path to wallpaper.json (defaults to <output>/wallpaper.json).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for CLI, links-file, or interactive execution."""
    args = parse_args(argv)
    base_output_dir = args.output.expanduser().resolve()
    json_path = args.json_path.expanduser().resolve() if args.json_path else None

    if args.sync_json:
        target_json, categories_count, images_count = sync_wallpaper_json(
            base_output_dir=base_output_dir,
            json_path=json_path,
        )
        print(
            f"Updated {target_json} with {categories_count} local category folder(s) "
            f"({images_count} local image link(s))."
        )
        return 0

    urls: List[str] = []

    if args.links_file:
        try:
            urls.extend(load_urls_from_file(args.links_file.expanduser()))
        except Exception as exc:
            print(f"Error reading links file: {exc}", file=sys.stderr)
            return 1

    for arg in args.urls:
        raw = arg.strip()
        if not raw:
            continue
        candidate_file = Path(raw).expanduser()
        if candidate_file.is_file():
            urls.extend(load_urls_from_file(candidate_file))
        else:
            urls.append(normalize_url(raw))

    urls = dedupe_urls(urls)

    if not urls and not args.links_file and not args.urls:
        default_file = find_default_links_file()
        if default_file is not None:
            file_urls = load_urls_from_file(default_file)
            if file_urls:
                print(f"Loaded {len(file_urls)} URL(s) from {default_file}")
                urls = file_urls

    if not urls:
        try:
            raw_input_urls = input("Enter wallpaper page URL or .txt file path: ").strip()
        except EOFError:
            raw_input_urls = ""
        for token in raw_input_urls.split():
            candidate_file = Path(token).expanduser()
            if candidate_file.is_file():
                urls.extend(load_urls_from_file(candidate_file))
            else:
                urls.append(normalize_url(token))
        urls = dedupe_urls(urls)

    if not urls:
        print("No URL provided. Exiting.")
        return 1

    if args.category and len(urls) > 1:
        print("Warning: --category is ignored when multiple URLs are provided.")

    total_downloaded = 0
    total_skipped = 0
    total_failed = 0

    for idx, url in enumerate(urls, start=1):
        if len(urls) > 1:
            print(f"\n=== Page {idx}/{len(urls)} ===")
        category_override = args.category if len(urls) == 1 else None
        try:
            _, downloaded, skipped, failed = download_page(
                page_url=url,
                base_output_dir=base_output_dir,
                category_override=category_override,
                workers=args.workers,
                overwrite=args.overwrite,
            )
            total_downloaded += downloaded
            total_skipped += skipped
            total_failed += failed
        except Exception as exc:
            print(f"Error processing {url}: {exc}", file=sys.stderr)
            total_failed += 1

    if len(urls) > 1:
        print(
            f"\nAll done across {len(urls)} pages! "
            f"Downloaded: {total_downloaded}, Skipped: {total_skipped}, Failed: {total_failed}"
        )

    if not args.no_json:
        target_json, categories_count, images_count = sync_wallpaper_json(
            base_output_dir=base_output_dir,
            json_path=json_path,
        )
        print(
            f"Updated {target_json} with {categories_count} local category folder(s) "
            f"({images_count} local image link(s))."
        )

    return 1 if total_failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
