from pathlib import Path
from collections import defaultdict
import pandas as pd
import re

TEXT_DIR = Path("output/text")

META_PATH = Path(
    "data/RQ1/merged_lak11_25.csv"
)

DENSITY_OUT_PATH = Path(
    "data/RQ1/ai_density_over_time.csv"
)

PREVALENCE_OUT_PATH = Path(
    "data/RQ1/rq1_paper_prevalence_by_year.csv"
)

# Excluded from RQ1 because no corresponding DOI-matched extracted text file
# was available in the source corpus used for the manuscript analysis.
EXCLUDED_DOIS = {
    "10.1145/3303772.3303816",
}

metadata = pd.read_csv(META_PATH)

year_stats = defaultdict(
    lambda: {
        "ai_mentions": 0,
        "total_words": 0,
        "paper_count": 0,
        "papers_with_ai": 0,
    }
)

for _, row in metadata.iterrows():
    doi = str(row["doi"])

    if doi in EXCLUDED_DOIS:
        continue

    year = int(row["year"])

    txt_name = doi.replace("/", "_") + ".txt"
    txt_path = TEXT_DIR / txt_name

    if not txt_path.exists():
        continue

    text = txt_path.read_text(
        encoding="utf-8",
        errors="ignore"
    ).lower()

    words = re.findall(r"\b\w+\b", text)

    # Narrow RQ1 definition:
    # standalone "AI" plus exact phrase "artificial intelligence"
    ai_count = len(re.findall(r"\bai\b", text))
    ai_count += text.count("artificial intelligence")

    year_stats[year]["ai_mentions"] += ai_count
    year_stats[year]["total_words"] += len(words)
    year_stats[year]["paper_count"] += 1

    if ai_count > 0:
        year_stats[year]["papers_with_ai"] += 1


rows = []

for year in sorted(year_stats):
    stats = year_stats[year]

    density = (
        stats["ai_mentions"]
        / stats["total_words"]
        * 10000
    )

    prevalence_percent = (
        stats["papers_with_ai"]
        / stats["paper_count"]
        * 100
    )

    rows.append(
        {
            "year": year,
            "paper_count": stats["paper_count"],
            "papers_with_ai": stats["papers_with_ai"],
            "papers_with_ai_percent": prevalence_percent,
            "ai_mentions": stats["ai_mentions"],
            "total_words": stats["total_words"],
            "density_per_10k_words": density,
        }
    )


df = pd.DataFrame(rows)

# Main yearly RQ1 results
df.to_csv(
    DENSITY_OUT_PATH,
    index=False
)

# Separate prevalence file used by Figure 1
prevalence_df = df[
    [
        "year",
        "paper_count",
        "papers_with_ai",
        "papers_with_ai_percent",
    ]
]

prevalence_df.to_csv(
    PREVALENCE_OUT_PATH,
    index=False
)

print(df.to_string(index=False))

print("\nTOTAL ANALYZED PAPERS:", df["paper_count"].sum())
print("TOTAL PAPERS WITH AI:", df["papers_with_ai"].sum())
print(
    "OVERALL PAPER PREVALENCE:",
    round(
        df["papers_with_ai"].sum()
        / df["paper_count"].sum()
        * 100,
        1,
    ),
    "%"
)

print("\nSaved:")
print(DENSITY_OUT_PATH)
print(PREVALENCE_OUT_PATH)