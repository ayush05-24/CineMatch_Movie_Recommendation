"""
Offline IMDb public non-commercial TSV credits fetcher & builder.
Downloads title.crew.tsv.gz, title.principals.tsv.gz, and name.basics.tsv.gz into
data/imdb/ and builds a compact SQLite cache (data/imdb/imdb_credits.sqlite)
mapping TMDB imdb_id (tconst) -> directors and top-4 lead cast.

Source: https://datasets.imdbws.com/ (IMDb Non-Commercial Datasets)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd

IMDB_URLS = {
    "title.crew.tsv.gz": "https://datasets.imdbws.com/title.crew.tsv.gz",
    "title.principals.tsv.gz": "https://datasets.imdbws.com/title.principals.tsv.gz",
    "name.basics.tsv.gz": "https://datasets.imdbws.com/name.basics.tsv.gz",
}


def _download_if_missing(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 1024:
        print(f"Using cached {dest.name} ({dest.stat().st_size / 1024**2:.1f} MB)")
        return dest

    print(f"Downloading {url} -> {dest} ...")
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "CineMatch-Credits-Fetcher/3.1"})
    tmp = dest.with_suffix(".part")
    written = 0
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)
    tmp.replace(dest)
    print(f"Downloaded {dest.name} ({written / 1024**2:.1f} MB in {time.perf_counter() - t0:.1f}s)")
    return dest


def collect_target_tconsts(tmdb_csv: Path, min_votes: int = 0) -> Set[str]:
    """Read valid imdb_id values from Released non-adult TMDB rows."""
    df = pd.read_csv(
        tmdb_csv,
        usecols=["status", "adult", "vote_count", "imdb_id"],
        low_memory=False,
    )
    df = df[df["status"].fillna("") == "Released"]
    if "adult" in df.columns:
        df = df[~df["adult"].fillna(False).astype(bool)]
    if min_votes > 0:
        vc = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0)
        df = df[vc >= min_votes]
    valid = df["imdb_id"].dropna().astype(str).str.strip()
    tconsts = {tid for tid in valid.tolist() if tid.startswith("tt")}
    print(f"Target TMDB IMDb IDs: {len(tconsts):,}")
    return tconsts


def build_credits_db(
    tmdb_csv: Path,
    cache_dir: Path,
    output_db: Path,
    min_votes: int = 0,
    force_download: bool = False,
) -> Path:
    t_all = time.perf_counter()
    target_tconsts = collect_target_tconsts(tmdb_csv, min_votes=min_votes)
    if not target_tconsts:
        raise RuntimeError("No valid IMDb IDs found in TMDB dataset.")

    crew_gz = _download_if_missing(IMDB_URLS["title.crew.tsv.gz"], cache_dir / "title.crew.tsv.gz", force_download)
    prin_gz = _download_if_missing(
        IMDB_URLS["title.principals.tsv.gz"], cache_dir / "title.principals.tsv.gz", force_download
    )
    name_gz = _download_if_missing(IMDB_URLS["name.basics.tsv.gz"], cache_dir / "name.basics.tsv.gz", force_download)

    directors_map: Dict[str, List[str]] = {}
    cast_map: Dict[str, List[str]] = defaultdict(list)
    needed_nconsts: Set[str] = set()

    print("Scanning title.crew.tsv.gz for directors...")
    t0 = time.perf_counter()
    with gzip.open(crew_gz, "rt", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            tconst = parts[0]
            if tconst not in target_tconsts:
                continue
            dirs_raw = parts[1]
            if dirs_raw and dirs_raw != "\\N":
                dir_ids = [d for d in dirs_raw.split(",")[:3] if d and d != "\\N"]
                if dir_ids:
                    directors_map[tconst] = dir_ids
                    needed_nconsts.update(dir_ids)
    print(f"Found directors for {len(directors_map):,} titles in {time.perf_counter() - t0:.1f}s")

    print("Scanning title.principals.tsv.gz for top-billed cast...")
    t0 = time.perf_counter()
    allowed_cats = {"actor", "actress", "self"}
    with gzip.open(prin_gz, "rt", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            tconst = parts[0]
            if tconst not in target_tconsts:
                continue
            cat = parts[3]
            if cat not in allowed_cats:
                continue
            lst = cast_map[tconst]
            if len(lst) >= 4:
                continue
            nconst = parts[2]
            if nconst and nconst != "\\N" and nconst not in lst:
                lst.append(nconst)
                needed_nconsts.add(nconst)
    print(
        f"Found lead cast for {len(cast_map):,} titles ({len(needed_nconsts):,} unique people) in {time.perf_counter() - t0:.1f}s"
    )

    print("Resolving people names in name.basics.tsv.gz...")
    t0 = time.perf_counter()
    nconst_to_name: Dict[str, str] = {}
    with gzip.open(name_gz, "rt", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            nc = parts[0]
            if nc in needed_nconsts:
                pname = parts[1].strip()
                if pname and pname != "\\N":
                    nconst_to_name[nc] = pname
    print(f"Resolved {len(nconst_to_name):,} names in {time.perf_counter() - t0:.1f}s")

    output_db.parent.mkdir(parents=True, exist_ok=True)
    if output_db.exists():
        output_db.unlink()

    print(f"Writing compact credits store to {output_db} ...")
    con = sqlite3.connect(str(output_db))
    try:
        con.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            CREATE TABLE credits (
                tconst TEXT PRIMARY KEY,
                directors_json TEXT NOT NULL,
                cast_json TEXT NOT NULL
            );
            """
        )
        all_tconsts = set(directors_map.keys()) | set(cast_map.keys())
        rows = []
        for tc in all_tconsts:
            d_names = [nconst_to_name[d] for d in directors_map.get(tc, []) if d in nconst_to_name][:3]
            c_names = [nconst_to_name[c] for c in cast_map.get(tc, []) if c in nconst_to_name][:4]
            if d_names or c_names:
                rows.append((tc, json.dumps(d_names, ensure_ascii=False), json.dumps(c_names, ensure_ascii=False)))
            if len(rows) >= 50000:
                con.executemany("INSERT INTO credits VALUES (?,?,?)", rows)
                rows.clear()
        if rows:
            con.executemany("INSERT INTO credits VALUES (?,?,?)", rows)
        con.commit()
        count = con.execute("SELECT COUNT(*) FROM credits").fetchone()[0]
    finally:
        con.close()

    print(
        f"Saved {count:,} enriched IMDb credit records in {time.perf_counter() - t_all:.1f}s "
        f"({output_db.stat().st_size / 1024**2:.1f} MB)"
    )
    return output_db


def load_credits_lookup(credits_db: Path) -> Dict[str, tuple[list[str], list[str]]]:
    """Load prebuilt IMDb credits SQLite DB into an in-memory map for fast batch joins."""
    if not credits_db.exists():
        return {}
    con = sqlite3.connect(f"{credits_db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        out: Dict[str, tuple[list[str], list[str]]] = {}
        for tconst, d_json, c_json in con.execute("SELECT tconst, directors_json, cast_json FROM credits"):
            out[str(tconst)] = (json.loads(d_json), json.loads(c_json))
        return out
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and index IMDb directors & lead cast for TMDB films.")
    parser.add_argument("--data", default="./data/TMDB_movie_dataset_v11.csv", help="Path to TMDB CSV.")
    parser.add_argument("--cache-dir", default="./data/imdb", help="Directory for cached .tsv.gz downloads.")
    parser.add_argument("--output-db", default="./data/imdb/imdb_credits.sqlite", help="Output SQLite DB.")
    parser.add_argument("--min-votes", type=int, default=0, help="Only index films with vote_count >= min-votes.")
    parser.add_argument("--force-download", action="store_true", help="Re-download TSV dumps.")
    args = parser.parse_args()

    build_credits_db(
        tmdb_csv=Path(args.data),
        cache_dir=Path(args.cache_dir),
        output_db=Path(args.output_db),
        min_votes=args.min_votes,
        force_download=args.force_download,
    )


if __name__ == "__main__":
    main()
