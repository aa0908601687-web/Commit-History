#!/usr/bin/env python3
"""Backfill WP-OS from official Taiwan Lottery annual archives plus current month API.

Atomic policy: incomplete, invalid, or conflicting official data aborts before
any repository CSV is replaced. Selection features remain limited to 5/10 draws.
"""
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from update_official_data import fetch, existing

DOWNLOAD_API = "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/ResultDownload"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/141 Safari/537.36",
    "Accept": "application/json",
    "Referer": "https://www.taiwanlottery.com/lotto/history/result_download/",
    "Origin": "https://www.taiwanlottery.com",
}
FIRST_YEAR = 2008


def request_bytes(url, accept="application/octet-stream", timeout=60):
    headers = dict(HEADERS)
    headers["Accept"] = accept
    with urlopen(Request(url, headers=headers), timeout=timeout) as response:
        return response.read()


def annual_download(year):
    # The official ResultDownload endpoint publishes this stable CDN path.
    path = (
        "https://cdn.taiwanlottery.com.tw/app/FilesForDownload/"
        f"Download/LottoResult/{year}.zip"
    )
    cache_dir = os.environ.get("HISTORY_ARCHIVE_DIR")
    if cache_dir:
        cached = Path(cache_dir) / f"{year}.zip"
        if not cached.is_file():
            raise FileNotFoundError(f"Pre-downloaded official archive missing: {cached}")
        return path, cached.read_bytes()
    return path, request_bytes(path)


def decode_csv(raw):
    for encoding in ("utf-8-sig", "cp950", "big5", "utf-16"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise UnicodeError("Official CSV encoding unsupported")


def parse_annual_zip(year, payload):
    rows = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = [name for name in archive.namelist() if not name.endswith("/")]
        if not files:
            raise ValueError(f"Official {year} ZIP is empty")
        for name in files:
            text = decode_csv(archive.read(name))
            reader = csv.reader(io.StringIO(text))
            header = next(reader, None)
            if not header:
                continue
            normalized = [cell.strip().lstrip("\ufeff") for cell in header]
            try:
                game_i = normalized.index("遊戲名稱")
                period_i = normalized.index("期別")
                number_i = [normalized.index(f"獎號{i}") for i in range(1, 7)]
            except ValueError:
                continue
            # The published schema names the extra field; its location is not
            # guaranteed. Never guess that it follows 獎號6, especially if
            # annual exports add or reorder sales/prize columns.
            extra_columns = [i for i, name in enumerate(normalized)
                             if name in ("第二區", "特別號")]
            for line in reader:
                if len(line) <= game_i or line[game_i].strip() != "威力彩":
                    continue
                if len(extra_columns) != 1:
                    raise ValueError(f"Official {year} 威力彩 CSV lacks an unambiguous second-zone header")
                second_i = extra_columns[0]
                if len(line) <= max(period_i, second_i, *number_i):
                    raise ValueError(f"Official {year} 威力彩 row has missing columns")
                period = line[period_i].strip()
                if period.isdigit() and len(period) == 8:
                    period = period.zfill(9)
                first = sorted(int(line[i].strip()) for i in number_i)
                if not line[second_i].strip():
                    raise ValueError(f"Official {year} 威力彩 row lacks second-zone number: {period}")
                second = int(line[second_i].strip())
                if not (period.isdigit() and len(period) == 9):
                    raise ValueError(f"Invalid official period in {year}: {period!r}")
                if len(set(first)) != 6 or not all(1 <= n <= 38 for n in first):
                    raise ValueError(f"Invalid first-zone numbers for {period}")
                if not 1 <= second <= 8:
                    raise ValueError(f"Invalid second-zone number for {period}")
                rows.append((period, first, second))
    if not rows:
        raise ValueError(f"No 威力彩 records found in official {year} archive")
    unique = {}
    for row in rows:
        if row[0] in unique and unique[row[0]] != row:
            raise ValueError(f"Conflicting official annual draw {row[0]}")
        unique[row[0]] = row
    return list(unique.values())


def render(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["draw_id", "first", "second"])
    for period, first, second in rows:
        writer.writerow([period, " ".join(f"{n:02d}" for n in first), f"{second:02d}"])
    return stream.getvalue()


def main():
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    archive = ROOT / "historical_archive.csv"
    saved = {row[0]: row for row in existing(archive)}
    official = {}
    sources = []

    for year in range(FIRST_YEAR, now.year + 1):
        err = None
        for attempt in range(4):
            try:
                path, payload = annual_download(year)
                year_rows = parse_annual_zip(year, payload)
                break
            except Exception as exc:
                err = exc
                if attempt != 3:
                    time.sleep((5, 10, 20)[attempt])
        else:
            raise RuntimeError(f"Official annual archive {year} inaccessible: {err}. No data changed.")
        for row in year_rows:
            if row[0] in official and official[row[0]] != row:
                raise ValueError(f"Conflicting official draw {row[0]}")
            official[row[0]] = row
        sources.append({"year": year, "path": path, "draws": len(year_rows)})
        time.sleep(2)

    # Annual files update monthly. Add the live current-month endpoint so the
    # archive also contains draws after the latest annual-file refresh.
    month = now.strftime("%Y-%m")
    previous_month = (now.date().replace(day=1) - dt.timedelta(days=1)).strftime("%Y-%m")
    live_months = [previous_month, month]
    live_rows = []
    for requested_month in live_months:
        try:
            live_rows.extend(fetch(requested_month))
        except ValueError as exc:
            # A valid empty response at the start of a new month can precede
            # its first scheduled draw. Only this exact case is tolerated.
            if requested_month == month and now.day == 1 and now.hour < 20 and str(exc) == "No official draws returned":
                continue
            raise RuntimeError(f"Official current month check {requested_month} inaccessible: {exc}. No data changed.") from exc
        except Exception as exc:
            raise RuntimeError(f"Official current month check {requested_month} inaccessible: {exc}. No data changed.") from exc
    for row in live_rows:
        if row[0] in official and official[row[0]] != row:
            raise ValueError(f"Annual/live conflict for official draw {row[0]}")
        official[row[0]] = row

    if len(official) < 1500:
        raise RuntimeError(f"Suspiciously incomplete official archive: {len(official)} draws; no update.")
    for key, row in saved.items():
        if key not in official or official[key] != row:
            raise ValueError(f"Existing draw {key} not independently confirmed; no data changed.")

    full = sorted(official.values(), key=lambda row: int(row[0]))
    if any(int(full[i][0]) >= int(full[i + 1][0]) for i in range(len(full) - 1)):
        raise RuntimeError("Invalid official period order")

    payload = render(full)
    paths = {
        ROOT / "historical_archive.csv": payload,
        # Keep the rolling 20-draw snapshot distinct from the full archive.
        ROOT / "historical_latest_20.csv": render(full[-20:]),
        ROOT / "historical_latest_10.csv": render(full[-10:]),
    }
    for path, data in paths.items():
        path.with_suffix(".csv.pending").write_text(data, encoding="utf-8")
    for path in paths:
        path.with_suffix(".csv.pending").replace(path)

    manifest = {
        "source": "Taiwan Lottery official annual ZIP archives + current-month API",
        "annual_archives": sources,
        "live_month": month,
        "live_months_checked": live_months,
        "draw_count": len(full),
        "first_draw": full[0][0],
        "last_draw": full[-1][0],
        "archive_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "feature_window": "last 5/10 draws only",
        "backtest_window": 15,
    }
    (ROOT / "history_backfill_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "annual_archives"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
