import pandas as pd
import matplotlib.pyplot as plt

# Paths
DENSITY_PATH = (
    "data/RQ1/"
    "ai_density_over_time.csv"
)

PREVALENCE_PATH = (
    "data/RQ1/"
    "rq1_paper_prevalence_by_year.csv"
)

OUTPUT_PATH = (
    "data/RQ1/"
    "ai_density_over_time.png"
)

# Read RQ1 results
density_df = pd.read_csv(DENSITY_PATH)
prevalence_df = pd.read_csv(PREVALENCE_PATH)

# Create two vertically stacked panels
fig, axes = plt.subplots(
    2,
    1,
    figsize=(10, 9),
    sharex=True
)

# ------------------------------------------------------------
# Panel A: normalized AI mention density
# ------------------------------------------------------------
axes[0].plot(
    density_df["year"],
    density_df["density_per_10k_words"],
    marker="o",
    linewidth=2
)

axes[0].set_title(
    "(a) Explicit AI Mention Density",
    fontsize=14
)

axes[0].set_ylabel(
    "AI Mentions per 10,000 Words",
    fontsize=11
)

axes[0].grid(True)

# ------------------------------------------------------------
# Panel B: paper-level prevalence
# ------------------------------------------------------------
axes[1].plot(
    prevalence_df["year"],
    prevalence_df["papers_with_ai_percent"],
    marker="o",
    linewidth=2
)

axes[1].set_title(
    "(b) Papers Containing at Least One Explicit AI Mention",
    fontsize=14
)

axes[1].set_xlabel(
    "Year",
    fontsize=11
)

axes[1].set_ylabel(
    "Papers with AI Mention (%)",
    fontsize=11
)

axes[1].set_ylim(0, 100)
axes[1].grid(True)

# Show every publication year
axes[1].set_xticks(density_df["year"])
axes[1].tick_params(axis="x", rotation=45)

fig.suptitle(
    "Explicit AI Discourse in LAK Papers (2011–2025)",
    fontsize=16
)

plt.tight_layout()

# Save figure
plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Graph saved successfully to: {OUTPUT_PATH}")