from pathlib import Path
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

META_PATH = Path(
    "data/RQ1/merged_lak11_25.csv"
)

OUT_DIR = Path(
    "data/RQ2"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

# These are the six topic centers from the LAK26 paper.
LAK26_LABELS = [
    "SRL & Study Strategies",
    "Dashboards & Theory",
    "Social Learning",
    "Automated Feedback",
    "Multimodal Analytics",
    "Outcome Prediction",
]

# Read metadata
df = pd.read_csv(META_PATH)

# Keep rows with usable abstracts
df = df[
    df["abstract"].notna()
].copy()

df["abstract"] = df["abstract"].astype(str).str.strip()

df = df[
    df["abstract"].str.len() > 20
].copy()

print("Papers with usable abstracts:", len(df))

# Load the same embedding model used in the LAK26 paper
print("Loading SentenceTransformer model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Creating abstract embeddings...")

embeddings = model.encode(
    df["abstract"].tolist(),
    show_progress_bar=True,
    normalize_embeddings=True,
)

print("Embedding shape:", embeddings.shape)

# ---------------------------------------------------
# 1. Check silhouette scores
# ---------------------------------------------------

print("\nSilhouette scores:")

silhouette_rows = []

for k in range(2, 11):

    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20,
    )

    labels = km.fit_predict(embeddings)

    score = silhouette_score(
        embeddings,
        labels,
        metric="cosine",
    )

    silhouette_rows.append({
        "k": k,
        "silhouette_score": score,
    })

    print(f"k={k}: {score:.4f}")

silhouette_df = pd.DataFrame(silhouette_rows)

silhouette_df.to_csv(
    OUT_DIR / "embedding_silhouette_scores.csv",
    index=False,
)

# ---------------------------------------------------
# 2. Use six clusters to match LAK26
# ---------------------------------------------------

kmeans = KMeans(
    n_clusters=6,
    random_state=42,
    n_init=20,
)

cluster_labels = kmeans.fit_predict(embeddings)

df["embedding_cluster"] = cluster_labels

# ---------------------------------------------------
# 3. Find representative papers for each cluster
# ---------------------------------------------------

representative_rows = []

for cluster_id in range(6):

    mask = cluster_labels == cluster_id

    cluster_embeddings = embeddings[mask]

    cluster_indices = np.where(mask)[0]

    centroid = cluster_embeddings.mean(axis=0).reshape(1, -1)

    similarities = cosine_similarity(
        cluster_embeddings,
        centroid
    ).flatten()

    top_positions = similarities.argsort()[-5:][::-1]

    print("\n")
    print("=" * 70)
    print("CLUSTER", cluster_id)
    print("=" * 70)

    for rank, position in enumerate(top_positions, start=1):

        original_index = cluster_indices[position]

        row = df.iloc[original_index]

        similarity = similarities[position]

        print(
            f"{rank}. {row['year']} | "
            f"{row['title']} | "
            f"similarity={similarity:.4f}"
        )

        representative_rows.append({
            "cluster": cluster_id,
            "rank": rank,
            "year": row["year"],
            "doi": row["doi"],
            "title": row["title"],
            "centroid_similarity": similarity,
        })

representative_df = pd.DataFrame(representative_rows)

representative_df.to_csv(
    OUT_DIR / "embedding_cluster_representative_papers.csv",
    index=False,
)

# ---------------------------------------------------
# 4. Save cluster assignments
# ---------------------------------------------------

assignment_cols = [
    "year",
    "doi",
    "title",
    "abstract",
]

assignment_df = df[assignment_cols].copy()

assignment_df["embedding_cluster"] = cluster_labels

assignment_df.to_csv(
    OUT_DIR / "embedding_cluster_assignments.csv",
    index=False,
)

# ---------------------------------------------------
# 5. Count papers in each cluster over time
# ---------------------------------------------------

cluster_year_counts = (
    assignment_df
    .groupby(["year", "embedding_cluster"])
    .size()
    .reset_index(name="paper_count")
)

cluster_year_counts.to_csv(
    OUT_DIR / "embedding_cluster_counts_by_year.csv",
    index=False,
)

# ---------------------------------------------------
# 6. Compare pre- and post-GenAI cluster centroids
# ---------------------------------------------------

periods = {
    "2011-2021": (2011, 2021),
    "2022-2023": (2022, 2023),
    "2024-2025": (2024, 2025),
}

centroid_rows = []

for cluster_id in range(6):

    cluster_mask = cluster_labels == cluster_id

    period_centroids = {}

    for period_name, (start, end) in periods.items():

        period_mask = (
            cluster_mask
            & (df["year"].values >= start)
            & (df["year"].values <= end)
        )

        period_embeddings = embeddings[period_mask]

        if len(period_embeddings) == 0:
            continue

        period_centroids[period_name] = period_embeddings.mean(axis=0)

    period_names = list(period_centroids.keys())

    for i in range(len(period_names)):
        for j in range(i + 1, len(period_names)):

            period_a = period_names[i]
            period_b = period_names[j]

            similarity = cosine_similarity(
                period_centroids[period_a].reshape(1, -1),
                period_centroids[period_b].reshape(1, -1),
            )[0][0]

            centroid_rows.append({
                "cluster": cluster_id,
                "period_1": period_a,
                "period_2": period_b,
                "cosine_similarity": similarity,
                "semantic_shift": 1 - similarity,
            })

centroid_df = pd.DataFrame(centroid_rows)

centroid_df.to_csv(
    OUT_DIR / "cluster_semantic_shift_over_time.csv",
    index=False,
)

print("\nSaved:")
print("embedding_silhouette_scores.csv")
print("embedding_cluster_representative_papers.csv")
print("embedding_cluster_assignments.csv")
print("embedding_cluster_counts_by_year.csv")
print("cluster_semantic_shift_over_time.csv")

print("\nDONE.")
