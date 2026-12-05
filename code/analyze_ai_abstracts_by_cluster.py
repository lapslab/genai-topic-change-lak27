from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

RQ1_DIR = Path("data/RQ1")
RQ2_DIR = Path("data/RQ2")
FIG_DIR = RQ2_DIR / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

META_PATH = RQ1_DIR / "merged_lak11_25.csv"
CLUSTER_PATH = RQ2_DIR / "embedding_cluster_assignments.csv"

OUT_PAPER_PATH = RQ2_DIR / "ai_abstract_paper_level.csv"
OUT_SUMMARY_PATH = RQ2_DIR / "ai_abstract_by_cluster_period.csv"

CLUSTER_NAMES = {
    0: "Social Learning",
    1: "Outcome Prediction",
    2: "Dashboards & Theory",
    3: "SRL & Study Strategies",
    4: "Automated Feedback",
    5: "Multimodal Analytics",
}

# General / traditional AI and ML terminology
GENERAL_AI_PATTERNS = [
    r"\bartificial intelligence\b",
    r"\bmachine learning\b",
    r"\bdeep learning\b",
    r"\bneural network\b",
    r"\bneural networks\b",
    r"\bnatural language processing\b",
    r"\bnlp\b",
]

# Generative AI / LLM terminology
GENAI_PATTERNS = [
    r"\bgenerative ai\b",
    r"\bgenerative artificial intelligence\b",
    r"\bgenai\b",
    r"\blarge language model\b",
    r"\blarge language models\b",
    r"\bllm\b",
    r"\bllms\b",
    r"\bgpt\b",
    r"\bchatgpt\b",
]


# Generic "AI" counted separately because AI can sometimes occur
# inside unrelated strings/abbreviations if not bounded carefully.
AI_ABBREVIATION_PATTERN = r"\bai\b"


def count_patterns(text, patterns):
    total = 0

    for pattern in patterns:
        total += len(
            re.findall(
                pattern,
                text,
                flags=re.IGNORECASE
            )
        )

    return total


def assign_period(year):
    if year <= 2021:
        return "2011-2021"
    elif year <= 2023:
        return "2022-2023"
    else:
        return "2024-2025"


# ---------------------------------------------------
# 1. Load metadata and cluster assignments
# ---------------------------------------------------

metadata = pd.read_csv(META_PATH)
clusters = pd.read_csv(CLUSTER_PATH)

print("Metadata rows:", len(metadata))
print("Cluster assignment rows:", len(clusters))

# We only need one copy of each cluster assignment
clusters = clusters[
    ["doi", "embedding_cluster"]
].copy()

df = metadata.merge(
    clusters,
    on="doi",
    how="inner"
)

df["cluster_name"] = df["embedding_cluster"].map(CLUSTER_NAMES)

print("Merged rows:", len(df))


# ---------------------------------------------------
# 2. Build title + abstract text
# ---------------------------------------------------

df["title"] = df["title"].fillna("").astype(str)
df["abstract"] = df["abstract"].fillna("").astype(str)

df["analysis_text"] = (
    df["title"]
    + " "
    + df["abstract"]
).str.lower()

df["abstract_word_count"] = (
    df["analysis_text"]
    .str.findall(r"\b\w+\b")
    .str.len()
)


# ---------------------------------------------------
# 3. Count AI terminology
# ---------------------------------------------------

general_ai_counts = []
genai_counts = []
ai_abbreviation_counts = []

for text in df["analysis_text"]:

    general_count = count_patterns(
        text,
        GENERAL_AI_PATTERNS
    )

    genai_count = count_patterns(
        text,
        GENAI_PATTERNS
    )

    ai_abbreviation_count = len(
        re.findall(
            AI_ABBREVIATION_PATTERN,
            text,
            flags=re.IGNORECASE
        )
    )

    general_ai_counts.append(general_count)
    genai_counts.append(genai_count)
    ai_abbreviation_counts.append(ai_abbreviation_count)


df["general_ai_mentions"] = general_ai_counts
df["genai_mentions"] = genai_counts
df["ai_abbreviation_mentions"] = ai_abbreviation_counts

# Broad AI combines general AI terms + explicit AI abbreviation + GenAI
df["broad_ai_mentions"] = (
    df["general_ai_mentions"]
    + df["ai_abbreviation_mentions"]
    + df["genai_mentions"]
)

df["has_general_ai"] = df["general_ai_mentions"] > 0
df["has_genai"] = df["genai_mentions"] > 0
df["has_broad_ai"] = df["broad_ai_mentions"] > 0

df["period"] = df["year"].apply(assign_period)


# ---------------------------------------------------
# 4. Calculate paper-level density
# ---------------------------------------------------

df["broad_ai_density_per_10k_words"] = (
    df["broad_ai_mentions"]
    / df["abstract_word_count"].replace(0, pd.NA)
    * 10000
)

df["genai_density_per_10k_words"] = (
    df["genai_mentions"]
    / df["abstract_word_count"].replace(0, pd.NA)
    * 10000
)


# ---------------------------------------------------
# 5. Save paper-level dataset
# ---------------------------------------------------

paper_columns = [
    "year",
    "doi",
    "title",
    "embedding_cluster",
    "cluster_name",
    "period",
    "abstract_word_count",
    "general_ai_mentions",
    "ai_abbreviation_mentions",
    "genai_mentions",
    "broad_ai_mentions",
    "has_general_ai",
    "has_genai",
    "has_broad_ai",
    "broad_ai_density_per_10k_words",
    "genai_density_per_10k_words",
]

df[paper_columns].to_csv(
    OUT_PAPER_PATH,
    index=False
)

print("\nSaved paper-level results to:")
print(OUT_PAPER_PATH)


# ---------------------------------------------------
# 6. Summarize by LAK26 cluster and period
# ---------------------------------------------------

summary = (
    df.groupby(
        [
            "embedding_cluster",
            "cluster_name",
            "period"
        ]
    )
    .agg(
        paper_count=("doi", "count"),
        broad_ai_papers=("has_broad_ai", "sum"),
        genai_papers=("has_genai", "sum"),
        broad_ai_mentions=("broad_ai_mentions", "sum"),
        genai_mentions=("genai_mentions", "sum"),
        total_words=("abstract_word_count", "sum"),
    )
    .reset_index()
)

summary["broad_ai_paper_percent"] = (
    summary["broad_ai_papers"]
    / summary["paper_count"]
    * 100
)

summary["genai_paper_percent"] = (
    summary["genai_papers"]
    / summary["paper_count"]
    * 100
)

summary["broad_ai_density_per_10k_words"] = (
    summary["broad_ai_mentions"]
    / summary["total_words"]
    * 10000
)

summary["genai_density_per_10k_words"] = (
    summary["genai_mentions"]
    / summary["total_words"]
    * 10000
)

summary.to_csv(
    OUT_SUMMARY_PATH,
    index=False
)


# ---------------------------------------------------
# 7. Print clean results
# ---------------------------------------------------

print("\n")
print("=" * 110)
print("TITLE + ABSTRACT AI ANALYSIS BY LAK26 TOPIC CENTER")
print("=" * 110)

print(
    summary[
        [
            "cluster_name",
            "period",
            "paper_count",
            "broad_ai_paper_percent",
            "genai_paper_percent",
            "broad_ai_density_per_10k_words",
            "genai_density_per_10k_words",
        ]
    ].to_string(index=False)
)

print("\nSaved summary to:")
print(OUT_SUMMARY_PATH)


# ---------------------------------------------------
# 8. Plot broad AI prevalence
# ---------------------------------------------------

period_order = [
    "2011-2021",
    "2022-2023",
    "2024-2025"
]

plt.figure(figsize=(12, 7))

for cluster_name in CLUSTER_NAMES.values():

    subset = summary[
        summary["cluster_name"] == cluster_name
    ].copy()

    subset["period"] = pd.Categorical(
        subset["period"],
        categories=period_order,
        ordered=True
    )

    subset = subset.sort_values("period")

    plt.plot(
        subset["period"],
        subset["broad_ai_paper_percent"],
        marker="o",
        linewidth=2,
        label=cluster_name
    )

plt.title(
    "AI References in LAK Titles and Abstracts by Topic Center"
)

plt.xlabel("Period")
plt.ylabel("Papers Referencing AI (%)")

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.grid(True)
plt.tight_layout()

broad_figure_path = (
    FIG_DIR
    / "abstract_ai_prevalence_by_lak26_cluster.png"
)

plt.savefig(
    broad_figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved broad AI figure to:")
print(broad_figure_path)


# ---------------------------------------------------
# 9. Plot GenAI prevalence
# ---------------------------------------------------

plt.figure(figsize=(12, 7))

for cluster_name in CLUSTER_NAMES.values():

    subset = summary[
        summary["cluster_name"] == cluster_name
    ].copy()

    subset["period"] = pd.Categorical(
        subset["period"],
        categories=period_order,
        ordered=True
    )

    subset = subset.sort_values("period")

    plt.plot(
        subset["period"],
        subset["genai_paper_percent"],
        marker="o",
        linewidth=2,
        label=cluster_name
    )

plt.title(
    "Generative AI / LLM References in LAK Titles and Abstracts"
)

plt.xlabel("Period")
plt.ylabel("Papers Referencing GenAI / LLMs (%)")

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.grid(True)
plt.tight_layout()

genai_figure_path = (
    FIG_DIR
    / "abstract_genai_prevalence_by_lak26_cluster.png"
)

plt.savefig(
    genai_figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved GenAI figure to:")
print(genai_figure_path)

print("\nDONE.")
