# Is Generative AI Reshaping Research Topics? Evidence from Fifteen Years of Learning Analytics

Supplementary code and results for the LAK27 short paper by Anirudh Harish and Conrad Borchers. We examine explicit AI discourse and changes in topical structure across Learning Analytics and Knowledge (LAK) conference papers published from 2011 to 2025.

## Citation

Harish, A., & Borchers, C. (forthcoming). Is generative AI reshaping research topics? Evidence from fifteen years of learning analytics. *Journal of Learning Analytics* (LAK27 proceedings).

## Data and setup

The analysis builds on the corpus of Švábenský et al. (2026): [paper](https://doi.org/10.1145/3785022.3785131) and [research materials](https://doi.org/10.5281/zenodo.18314709).

From the repository root, create a Python environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The original analysis used Python 3.14.2. Obtain the upstream merged metadata (`merged_lak11_25.csv`) from the research materials and place it in `data/RQ1/`. Obtain conference PDFs through authorized sources and place them in `pdfs/`, using the naming conventions expected by the extraction and analysis scripts. Extracted text belongs in `output/text/`. Conference PDFs and extracted full texts are not distributed with this repository.

The metadata corpus comprises 936 papers. RQ1 uses 935 papers with extracted full text, and RQ2 uses 934 papers with usable abstracts. The excluded papers and their DOIs are documented in [`data/excluded_papers.csv`](data/excluded_papers.csv).

## Reproducing the analyses

Run the commands below from the repository root after preparing the inputs described above. The scripts generate intermediate files locally; the source metadata and intermediate files are not all tracked in Git.

### RQ1: AI discourse over time

```bash
python code/extract_pdf_text.py
python code/ai_density_over_time.py
python code/plot_ai_density_side_by_side.py
```

`ai_density_over_time.py` computes annual AI mention density (mentions per 10,000 words) and paper-level prevalence. `plot_ai_density_side_by_side.py` produces Figure 1 in PDF and PNG format in `results/`. The original stacked plot can also be generated using `code/plot_ai_density.py`.

### RQ2: AI prevalence, topical structure, and semantic change

```bash
python code/compare_lak15_clusters.py
python code/analyze_ai_abstracts_by_cluster.py
python code/k5_sensitivity_analysis.py
python code/k7_sensitivity_analysis.py
python code/build_final_rq2_summary.py
```

Abstracts are encoded using `all-MiniLM-L6-v2` with L2 normalization. The primary six-cluster solution is compared with five- and seven-cluster solutions. K-means uses `random_state=42` and `n_init=20`. Broad AI and GenAI references are identified in paper titles and abstracts, and the analysis compares 2011–2021, 2022–2023, and 2024–2025.

### Baseline-resampling analysis

```bash
python code/bootstrap_check.py \
  --metadata data/RQ1/merged_lak11_25.csv \
  --draws 10000 \
  --output data/RQ2/bootstrap_semantic_shift.csv
```

The script checks the reproduced centroid distances and recent sample sizes before drawing 10,000 historical resamples per aligned topic. Results include observed distances, reference distribution quantiles, and Holm-adjusted upper-tail p-values. The benchmark conditions on the fitted clusters and the empirical historical baseline.

## Repository structure

| Path | Contents |
| --- | --- |
| `code/` | Full-text extraction, RQ1 and RQ2 analysis, clustering sensitivity checks, bootstrap analysis, and plotting scripts |
| `data/RQ1/` | Metadata and annual RQ1 results (generated locally) |
| `data/RQ2/` | RQ2 intermediate outputs and committed bootstrap results |
| `data/excluded_papers.csv` | Titles, conference years, DOIs, and reasons for corpus exclusions |
| `pdfs/` | Local input PDFs (not distributed) |
| `output/text/` | Locally extracted full text (not distributed) |
| `results/` | Manuscript figures |
| `requirements.txt` | Python dependencies |
| `LICENSE` | Repository license |

## Results

- [Figure 1: AI discourse in LAK, 2011–2025 (PDF)](results/figure1_ai_density_horizontal.pdf)
- [Baseline-resampling summary (CSV)](data/RQ2/bootstrap_semantic_shift.csv)
- [Baseline-resampling distributions (NPZ)](data/RQ2/bootstrap_semantic_shift.npz)

## Contact

Anirudh Harish (corresponding author): anirudhharish672@gmail.com
