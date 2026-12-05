from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


RQ2_DIR = Path("data/RQ2")
FIG_DIR = RQ2_DIR / "figures"

AI_PATH = RQ2_DIR / "ai_abstract_by_cluster_period.csv"
SHIFT_PATH = RQ2_DIR / "cluster_semantic_shift_over_time.csv"
K7_PATH = RQ2_DIR / "k7_vs_k6_mapping.csv"

OUT_PATH = RQ2_DIR / "final_rq2_summary.csv"
FIG_PATH = FIG_DIR / "final_ai_change_vs_semantic_shift.png"

FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------
# Published LAK26 cluster mapping
# ---------------------------------------------------

CLUSTER_NAMES = {
    0: "Social Learning",
    1: "Outcome Prediction",
    2: "Dashboards & Theory",
    3: "SRL & Study Strategies",
    4: "Automated Feedback",
    5: "Multimodal Analytics",
}

TOPIC_ORDER = [
    "SRL & Study Strategies",
    "Dashboards & Theory",
    "Social Learning",
    "Automated Feedback",
    "Multimodal Analytics",
    "Outcome Prediction",
]


# ---------------------------------------------------
# 1. Load abstract-level AI results
# ---------------------------------------------------

ai = pd.read_csv(AI_PATH)

print("Loaded AI summary:", len(ai), "rows")


# Broad AI prevalence by period
broad = ai.pivot(
    index="cluster_name",
    columns="period",
    values="broad_ai_paper_percent"
).reset_index()

broad = broad.rename(
    columns={
        "2011-2021": "broad_ai_2011_2021_percent",
        "2022-2023": "broad_ai_2022_2023_percent",
        "2024-2025": "broad_ai_2024_2025_percent",
    }
)


# GenAI prevalence in the recent period
genai_recent = ai[
    ai["period"] == "2024-2025"
][
    [
        "cluster_name",
        "paper_count",
        "genai_paper_percent"
    ]
].copy()

genai_recent = genai_recent.rename(
    columns={
        "paper_count": "papers_2024_2025",
        "genai_paper_percent": "genai_2024_2025_percent",
    }
)


# ---------------------------------------------------
# 2. Load semantic-shift results
# ---------------------------------------------------

shift = pd.read_csv(SHIFT_PATH)

shift = shift[
    (shift["period_1"] == "2011-2021")
    &
    (shift["period_2"] == "2024-2025")
].copy()

shift["cluster_name"] = (
    shift["cluster"]
    .map(CLUSTER_NAMES)
)

shift = shift[
    [
        "cluster_name",
        "cosine_similarity",
        "semantic_shift"
    ]
].copy()

shift = shift.rename(
    columns={
        "cosine_similarity":
            "centroid_similarity_2011_2021_to_2024_2025",

        "semantic_shift":
            "semantic_shift_2011_2021_to_2024_2025",
    }
)


# ---------------------------------------------------
# 3. Summarize k=7 sensitivity results
# ---------------------------------------------------

k7 = pd.read_csv(K7_PATH)

k7_rows = []

for center, group in k7.groupby("dominant_lak26_center"):

    group = group.sort_values(
        "percent_from_dominant_k6",
        ascending=False
    )

    cluster_details = "; ".join(
        [
            f"K7-{int(row['k7_cluster'])} "
            f"({row['percent_from_dominant_k6']:.1f}%)"
            for _, row in group.iterrows()
        ]
    )

    k7_rows.append(
        {
            "cluster_name": center,
            "k7_cluster_count": len(group),
            "k7_max_purity_percent":
                group["percent_from_dominant_k6"].max(),
            "k7_mean_purity_percent":
                group["percent_from_dominant_k6"].mean(),
            "k7_mapping_details": cluster_details,
        }
    )


k7_summary = pd.DataFrame(k7_rows)


# ---------------------------------------------------
# 4. Merge everything
# ---------------------------------------------------

final = broad.merge(
    genai_recent,
    on="cluster_name",
    how="left"
)

final = final.merge(
    shift,
    on="cluster_name",
    how="left"
)

final = final.merge(
    k7_summary,
    on="cluster_name",
    how="left"
)


# ---------------------------------------------------
# 5. Add simple structural interpretation
# ---------------------------------------------------

def describe_k7_structure(row):

    if row["k7_cluster_count"] > 1:
        return "Split under k=7"

    if row["k7_max_purity_percent"] >= 85:
        return "Stable under k=7"

    return "Mixed under k=7"


final["k7_structure"] = final.apply(
    describe_k7_structure,
    axis=1
)


# ---------------------------------------------------
# 6. Put topic centers in publication order
# ---------------------------------------------------

final["cluster_name"] = pd.Categorical(
    final["cluster_name"],
    categories=TOPIC_ORDER,
    ordered=True
)

final = final.sort_values(
    "cluster_name"
).reset_index(drop=True)


# ---------------------------------------------------
# 7. Round publication-facing values
# ---------------------------------------------------

percent_columns = [
    "broad_ai_2011_2021_percent",
    "broad_ai_2022_2023_percent",
    "broad_ai_2024_2025_percent",
    "genai_2024_2025_percent",
    "k7_max_purity_percent",
    "k7_mean_purity_percent",
]

for col in percent_columns:
    final[col] = final[col].round(1)

final[
    "centroid_similarity_2011_2021_to_2024_2025"
] = final[
    "centroid_similarity_2011_2021_to_2024_2025"
].round(4)

final[
    "semantic_shift_2011_2021_to_2024_2025"
] = final[
    "semantic_shift_2011_2021_to_2024_2025"
].round(4)


# ---------------------------------------------------
# 8. Save final summary table
# ---------------------------------------------------

final.to_csv(
    OUT_PATH,
    index=False
)

print("\n")
print("=" * 130)
print("FINAL RQ2 SUMMARY")
print("=" * 130)

display_columns = [
    "cluster_name",
    "broad_ai_2011_2021_percent",
    "broad_ai_2022_2023_percent",
    "broad_ai_2024_2025_percent",
    "genai_2024_2025_percent",
    "semantic_shift_2011_2021_to_2024_2025",
    "k7_structure",
    "k7_mapping_details",
]

print(
    final[
        display_columns
    ].to_string(index=False)
)

print("\nSaved final summary to:")
print(OUT_PATH)


# ---------------------------------------------------
# 9. Create main publication figure
# ---------------------------------------------------

plt.figure(figsize=(10, 7))

# Change in broad-AI prevalence from historical to recent period
x = (
    final["broad_ai_2024_2025_percent"]
    - final["broad_ai_2011_2021_percent"]
)

# Semantic shift over the same historical-to-recent comparison
y = final[
    "semantic_shift_2011_2021_to_2024_2025"
]

plt.scatter(
    x,
    y,
    s=120,
    alpha=0.75
)

label_settings = {
    "SRL & Study Strategies": ((6, 6), "left"),
    "Dashboards & Theory": ((6, 6), "left"),
    "Social Learning": ((6, 6), "left"),
    "Automated Feedback": ((-8, 6), "right"),
    "Multimodal Analytics": ((-8, 8), "right"),
    "Outcome Prediction": ((8, -12), "left"),
}

for i, row in final.iterrows():
    offset, alignment = label_settings[row["cluster_name"]]

    plt.annotate(
        row["cluster_name"],
        (
            x.loc[i],
            row["semantic_shift_2011_2021_to_2024_2025"]
        ),
        xytext=offset,
        textcoords="offset points",
        fontsize=9,
        ha=alignment
    )

plt.xlabel(
    "Increase in Broad-AI Prevalence, 2011–2021 to 2024–2025 (percentage points)"
)

plt.ylabel(
    "Semantic Shift, 2011–2021 to 2024–2025"
)

plt.title(
    "Growth in AI Prevalence and Semantic Shift Across LAK Topic Centers"
)

plt.grid(True)
plt.tight_layout()

plt.savefig(
    FIG_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved final figure to:")
print(FIG_PATH)

print("\nDONE.")
