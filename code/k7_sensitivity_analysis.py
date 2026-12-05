from pathlib import Path
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


RQ1_DIR = Path("data/RQ1")
RQ2_DIR = Path("data/RQ2")

META_PATH = RQ1_DIR / "merged_lak11_25.csv"
K6_PATH = RQ2_DIR / "embedding_cluster_assignments.csv"
AI_PATH = RQ2_DIR / "ai_abstract_paper_level.csv"

ASSIGNMENT_OUT = RQ2_DIR / "k7_cluster_assignments.csv"
REPRESENTATIVE_OUT = RQ2_DIR / "k7_representative_papers.csv"
PERIOD_OUT = RQ2_DIR / "k7_ai_by_period.csv"
COMPARISON_OUT = RQ2_DIR / "k7_vs_k6_mapping.csv"


# Our previously validated mapping of k=6 clusters
# to the LAK26 topic centers
K6_NAMES = {
    0: "Social Learning",
    1: "Outcome Prediction",
    2: "Dashboards & Theory",
    3: "SRL & Study Strategies",
    4: "Automated Feedback",
    5: "Multimodal Analytics",
}


def assign_period(year):
    if year <= 2021:
        return "2011-2021"
    elif year <= 2023:
        return "2022-2023"
    else:
        return "2024-2025"


# ---------------------------------------------------
# 1. Load and clean abstracts
# ---------------------------------------------------

df = pd.read_csv(META_PATH)

df = df[df["abstract"].notna()].copy()

df["abstract"] = (
    df["abstract"]
    .astype(str)
    .str.strip()
)

df = df[df["abstract"].str.len() > 20].copy()

df = df.reset_index(drop=True)

print("Papers with usable abstracts:", len(df))


# ---------------------------------------------------
# 2. Create the same MiniLM embeddings
# ---------------------------------------------------

print("\nLoading all-MiniLM-L6-v2...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Creating abstract embeddings...")

embeddings = model.encode(
    df["abstract"].tolist(),
    show_progress_bar=True,
    normalize_embeddings=True,
)

print("Embedding shape:", embeddings.shape)


# ---------------------------------------------------
# 3. Run k = 7
# ---------------------------------------------------

kmeans7 = KMeans(
    n_clusters=7,
    random_state=42,
    n_init=20,
)

k7_labels = kmeans7.fit_predict(embeddings)

df["k7_cluster"] = k7_labels

score = silhouette_score(
    embeddings,
    k7_labels,
    metric="cosine",
)

print("\nK=7 silhouette score:")
print(round(score, 6))


# ---------------------------------------------------
# 4. Find representative papers
# ---------------------------------------------------

representative_rows = []

print("\n")
print("=" * 100)
print("K=7 REPRESENTATIVE PAPERS")
print("=" * 100)

for cluster_id in range(7):

    mask = k7_labels == cluster_id

    cluster_embeddings = embeddings[mask]

    cluster_indices = np.where(mask)[0]

    centroid = (
        cluster_embeddings
        .mean(axis=0)
        .reshape(1, -1)
    )

    similarities = cosine_similarity(
        cluster_embeddings,
        centroid
    ).flatten()

    top_positions = (
        similarities
        .argsort()[-5:][::-1]
    )

    print("\n")
    print("-" * 80)
    print("K7 CLUSTER", cluster_id)
    print("-" * 80)

    for rank, position in enumerate(
        top_positions,
        start=1
    ):

        original_index = cluster_indices[position]

        row = df.iloc[original_index]

        sim = similarities[position]

        print(
            f"{rank}. "
            f"{row['year']} | "
            f"{row['title']} | "
            f"similarity={sim:.4f}"
        )

        representative_rows.append({
            "k7_cluster": cluster_id,
            "rank": rank,
            "year": row["year"],
            "doi": row["doi"],
            "title": row["title"],
            "centroid_similarity": sim,
        })


representative_df = pd.DataFrame(
    representative_rows
)

representative_df.to_csv(
    REPRESENTATIVE_OUT,
    index=False
)


# ---------------------------------------------------
# 5. Save k7 assignments
# ---------------------------------------------------

assignment_df = df[
    [
        "year",
        "doi",
        "title",
        "abstract",
        "k7_cluster",
    ]
].copy()

assignment_df.to_csv(
    ASSIGNMENT_OUT,
    index=False
)


# ---------------------------------------------------
# 6. Compare k7 clusters with the existing k6 centers
# ---------------------------------------------------

k6 = pd.read_csv(K6_PATH)

k6 = k6[
    [
        "doi",
        "embedding_cluster"
    ]
].copy()

k6 = k6.rename(
    columns={
        "embedding_cluster": "k6_cluster"
    }
)

comparison = assignment_df.merge(
    k6,
    on="doi",
    how="inner"
)

comparison["k6_name"] = (
    comparison["k6_cluster"]
    .map(K6_NAMES)
)

mapping_rows = []

for k7_cluster in range(7):

    subset = comparison[
        comparison["k7_cluster"] == k7_cluster
    ]

    counts = (
        subset["k6_cluster"]
        .value_counts()
    )

    dominant_k6 = counts.index[0]
    dominant_count = counts.iloc[0]

    total = len(subset)

    dominant_share = (
        dominant_count / total * 100
    )

    mapping_rows.append({
        "k7_cluster": k7_cluster,
        "paper_count": total,
        "dominant_k6_cluster": dominant_k6,
        "dominant_lak26_center":
            K6_NAMES[dominant_k6],
        "percent_from_dominant_k6":
            dominant_share,
    })


mapping_df = pd.DataFrame(mapping_rows)

mapping_df.to_csv(
    COMPARISON_OUT,
    index=False
)


print("\n")
print("=" * 100)
print("HOW K=7 RELATES TO THE ORIGINAL SIX CENTERS")
print("=" * 100)

print(
    mapping_df
    .round(1)
    .to_string(index=False)
)


# ---------------------------------------------------
# 7. Merge abstract AI / GenAI results
# ---------------------------------------------------

ai = pd.read_csv(AI_PATH)

ai = ai[
    [
        "doi",
        "has_broad_ai",
        "has_genai",
    ]
].copy()

analysis = assignment_df.merge(
    ai,
    on="doi",
    how="left"
)

analysis["period"] = (
    analysis["year"]
    .apply(assign_period)
)


period_summary = (
    analysis
    .groupby(
        [
            "k7_cluster",
            "period"
        ]
    )
    .agg(
        paper_count=("doi", "count"),
        broad_ai_papers=("has_broad_ai", "sum"),
        genai_papers=("has_genai", "sum"),
    )
    .reset_index()
)


period_summary["broad_ai_percent"] = (
    period_summary["broad_ai_papers"]
    / period_summary["paper_count"]
    * 100
)

period_summary["genai_percent"] = (
    period_summary["genai_papers"]
    / period_summary["paper_count"]
    * 100
)


period_summary.to_csv(
    PERIOD_OUT,
    index=False
)


print("\n")
print("=" * 100)
print("AI / GENAI PREVALENCE IN K=7 CLUSTERS")
print("=" * 100)

print(
    period_summary[
        [
            "k7_cluster",
            "period",
            "paper_count",
            "broad_ai_percent",
            "genai_percent",
        ]
    ]
    .round(1)
    .to_string(index=False)
)


# ---------------------------------------------------
# 8. Special 2024-2025 summary
# ---------------------------------------------------

recent = period_summary[
    period_summary["period"]
    == "2024-2025"
].copy()

recent = recent.sort_values(
    "genai_percent",
    ascending=False
)

print("\n")
print("=" * 100)
print("2024-2025 K=7 CLUSTERS RANKED BY GENAI PREVALENCE")
print("=" * 100)

print(
    recent[
        [
            "k7_cluster",
            "paper_count",
            "broad_ai_percent",
            "genai_percent",
        ]
    ]
    .round(1)
    .to_string(index=False)
)


print("\nSaved:")
print(ASSIGNMENT_OUT)
print(REPRESENTATIVE_OUT)
print(PERIOD_OUT)
print(COMPARISON_OUT)

print("\nDONE.")
