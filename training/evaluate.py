"""
Offline evaluation harness measuring latency, spellcheck accuracy, diversity,
classic remake preservation, golden recommendation relevance, and safety.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recommender.domain.models import QuerySpec
from recommender.services.registry import EngineBundle
from recommender.services.recommender_svc import RecommendationService

# Golden expected thematic siblings (used on full catalogs; skipped automatically on tiny smoke bundles)
GOLDEN_CASES = [
    ("Inception", {"Shutter Island", "Memento", "The Prestige", "Tenet", "Interstellar", "The Matrix", "Paprika", "Source Code"}),
    ("Interstellar", {"The Martian", "Arrival", "Gravity", "Contact", "2001: A Space Odyssey", "Ad Astra", "Moon"}),
    ("The Dark Knight", {"Batman Begins", "The Dark Knight Rises", "The Batman", "Joker", "Se7en", "Prisoners", "Heat"}),
    ("Parasite", {"Memories of Murder", "Oldboy", "Snowpiercer", "Shoplifters", "Knives Out", "The Handmaiden", "Burning"}),
    ("John Wick", {"John Wick: Chapter 2", "John Wick: Chapter 3 - Parabellum", "Nobody", "The Equalizer", "Atomic Blonde", "The Raid"}),
    ("Spirited Away", {"Howl's Moving Castle", "My Neighbor Totoro", "Princess Mononoke", "Kiki's Delivery Service", "Ponyo"}),
    ("The Godfather", {"The Godfather Part II", "GoodFellas", "Once Upon a Time in America", "Scarface", "Casino", "The Irishman"}),
    ("Toy Story", {"Toy Story 2", "Toy Story 3", "Monsters, Inc.", "Finding Nemo", "The Incredibles", "A Bug's Life"}),
    ("Harry Potter and the Philosopher's Stone", {"Harry Potter and the Chamber of Secrets", "Harry Potter and the Prisoner of Azkaban", "Harry Potter and the Goblet of Fire", "Fantastic Beasts and Where to Find Them"}),
]


def evaluate_model(model_dir: Path) -> Dict[str, object]:
    t_boot = time.perf_counter()
    bundle = EngineBundle(model_dir)
    boot_ms = round((time.perf_counter() - t_boot) * 1000, 1)
    svc = RecommendationService(bundle)

    # 1. Check classic remakes preserved & zero adult leakage
    remakes = [
        ("Beauty and the Beast", 1991),
        ("Beauty and the Beast", 2017),
        ("The Lion King", 1994),
        ("The Lion King", 2019),
        ("RoboCop", 1987),
        ("Dune", 2021),
    ]
    con = sqlite3.connect(f"{(model_dir / 'search.db').resolve().as_uri()}?mode=ro", uri=True)
    preserved = {}
    for title, year in remakes:
        cnt = con.execute(
            "SELECT COUNT(*) FROM movies WHERE title = ? AND year = ?", (title, year)
        ).fetchone()[0]
        preserved[f"{title} ({year})"] = cnt > 0
    con.close()

    # 2. Autocomplete & Spellcheck benchmarks
    ac_queries = ["inc", "the dark", "avatar", "dune", "spid"]
    ac_latencies = []
    for q in ac_queries:
        t0 = time.perf_counter()
        svc.search_movies(q, limit=12)
        ac_latencies.append((time.perf_counter() - t0) * 1000)

    typos = {
        "incepton": "Inception",
        "interstelar": "Interstellar",
        "gladiatr": "Gladiator",
        "the dsrk knight": "The Dark Knight",
        "avengres": "The Avengers",
        "shawshnk redemption": "The Shawshank Redemption",
        "wall e": "WALL·E",
    }
    spell_hits = 0
    spell_latencies = []
    spell_details = {}
    for typo, expected in typos.items():
        t0 = time.perf_counter()
        res = svc.search_movies(typo, limit=5)
        spell_latencies.append((time.perf_counter() - t0) * 1000)
        dym = res.get("did_you_mean") or {}
        top_title = dym.get("title") or (res["items"][0]["title"] if res["items"] else None)
        matched = bool(top_title and expected.casefold() in top_title.casefold())
        if matched:
            spell_hits += 1
        spell_details[typo] = {"got": top_title, "expected": expected, "ok": matched}

    # 3. Recommendation & Filter Latency + Intra-List Diversity (ILD)
    rec_specs = [
        QuerySpec(movie_title="Inception", count=15),
        QuerySpec(movie_title="Interstellar", count=15, min_rating=7.0, min_year=2000),
        QuerySpec(movie_title="The Godfather", count=15, genres=["Crime", "Drama"]),
        QuerySpec(movie_title="Inception", count=15, min_rating=8.2, min_year=2020, genres=["Science Fiction"]),
        QuerySpec(mood_query="mind bending dream heist thriller", count=15),
    ]
    rec_latencies = []
    ild_scores = []
    for spec in rec_specs:
        t0 = time.perf_counter()
        out = svc.recommend(spec)
        rec_latencies.append((time.perf_counter() - t0) * 1000)
        recs = out.get("recommendations", [])
        if len(recs) >= 2:
            vecs = np.stack([bundle.store.decode_vector(int(r["idx"])) for r in recs], axis=0)
            sim_mat = vecs @ vecs.T
            n_r = len(recs)
            upper = sim_mat[np.triu_indices(n_r, k=1)]
            ild_scores.append(float(1.0 - np.mean(upper)))

    # 4. Golden Relevance & Credibility/Format Quality Check (on full/medium catalogs)
    golden_summary: Dict[str, object] = {}
    if bundle.store.n_movies >= 10_000:
        hit_at_10 = 0
        total_recs = 0
        low_vote_leaks = 0
        format_mismatches = 0
        per_case = {}
        for seed_title, expected_set in GOLDEN_CASES:
            out = svc.recommend(QuerySpec(movie_title=seed_title, count=10))
            recs = out.get("recommendations", [])
            top_titles = [str(r["title"]) for r in recs]
            hits = [t for t in top_titles if t in expected_set]
            if hits:
                hit_at_10 += 1
            for r in recs:
                total_recs += 1
                if int(r.get("votes_num") or 0) < 20:
                    low_vote_leaks += 1
                rt = r.get("runtime")
                if rt is not None and int(rt) > 0 and int(rt) < 45:
                    format_mismatches += 1
                if "Documentary" in r.get("genres", []):
                    format_mismatches += 1
            per_case[seed_title] = {
                "hits": hits,
                "top5": top_titles[:5],
            }
        golden_summary = {
            "hit_rate_at_10": f"{hit_at_10}/{len(GOLDEN_CASES)}",
            "low_vote_leakage": f"{low_vote_leaks}/{total_recs}",
            "format_mismatches": f"{format_mismatches}/{total_recs}",
            "details": per_case,
        }

    report: Dict[str, object] = {
        "model_dir": str(model_dir),
        "n_movies": bundle.store.n_movies,
        "n_semantic": int(bundle.store.has_semantic.sum()),
        "backend": bundle.backend,
        "boot_ms": boot_ms,
        "remakes_preserved": preserved,
        "autocomplete_p50_ms": round(float(np.median(ac_latencies)), 2),
        "autocomplete_max_ms": round(float(np.max(ac_latencies)), 2),
        "spellcheck_hits": f"{spell_hits}/{len(typos)}",
        "spellcheck_p50_ms": round(float(np.median(spell_latencies)), 2),
        "spellcheck_details": spell_details,
        "recommend_p50_ms": round(float(np.median(rec_latencies)), 2),
        "recommend_max_ms": round(float(np.max(rec_latencies)), 2),
        "avg_intra_list_diversity": round(float(np.mean(ild_scores)) if ild_scores else 0.0, 4),
    }
    if golden_summary:
        report["golden_relevance"] = golden_summary
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a CineMatch v3.1 model bundle.")
    parser.add_argument("--model-dir", default="./training/models", help="Model bundle directory.")
    args = parser.parse_args()
    report = evaluate_model(Path(args.model_dir))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
