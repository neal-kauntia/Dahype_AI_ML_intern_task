# Dahype · AI/ML Intern Task

**Author:** Neal Kauntia\
**Notebook:** `Dahype_Intern_Task_Neal_Kauntia.ipynb`

This repository contains my submission for the Dahype AI/ML Intern Task, structured into a single self-contained Jupyter notebook:

1. **Task 1 — How Twitter's "For You" Feed Works:** A concise summary of Twitter's 2023 open-source recommendation funnel (`home-mixer`, `SimClusters`, `heavy-ranker`, and post-ranking heuristics) and how it maps to Dahype's Circles and Spheres.
2. **Task 2 — Sphere Recommender System:** An end-to-end implicit-feedback recommender built from scratch on MovieLens `ml-latest-small` (treating movies as **spheres** and ratings as binary **joins**), covering warm recommendations, cold-start users, cold-start spheres, and social/friend signals.
3. **Appendix — Task 1 System Design Deep Dive:** Optional detailed notes covering the SimClusters mathematical formulation, heavy-ranker engagement weights, and why Task 2 uses EASE/ALS/Content rather than SimClusters at this scale.

---

## Key Results (Task 2)

Evaluated on a **per-user temporal split** (each user's latest 20% of joins held out for testing; latest 15% of training joins used for validation tuning) across **610 users**, **9,724 spheres**, and **100,836 joins** (`K = 10`).

### 1. Warm-User Recommendations (Test Set)

| Model | Recall@10 | Precision@10 | HitRate@10 | NDCG@10 | Coverage@10 | Lift vs. Popularity (NDCG) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random | 0.0010 | 0.0028 | 0.0262 | 0.0027 | 46.8% | 0.03× |
| Popularity *(baseline)* | 0.0398 | 0.0743 | 0.3869 | 0.0880 | 1.0% | 1.00× |
| Content | 0.0061 | 0.0123 | 0.1066 | 0.0131 | 13.1% | 0.15× |
| Item-kNN | 0.0632 | 0.1067 | 0.5115 | 0.1207 | 2.1% | 1.37× |
| ALS | 0.0681 | 0.1141 | 0.5344 | 0.1249 | 6.3% | 1.42× |
| EASE | 0.0679 | 0.1144 | 0.5377 | 0.1259 | 6.7% | 1.43× |
| **Hybrid** | **0.0714** | **0.1182** | **0.5656** | **0.1295** | **6.1%** | **1.47×** |

### 2. Cold-Start & Social Signals

* **Brand-New User (Section 5):** Pure collaborative filtering underperforms Popularity (`0.0751` NDCG@10) for the first 1–5 joins. A popularity-anchored blend smoothly hands over to personalization, overtaking Popularity around 10 joins (`0.0794`) and reaching `0.0898` at 20 joins and `0.0923` at 50 joins.
* **Brand-New Sphere (Section 6):** Holding out 547 established spheres (0 joins in training), combining direct content matching (genres, decade, TF-IDF tags) with Ridge-predicted ALS taste vectors achieves **`0.2005` NDCG@10** and **`69.0%` HitRate@10** (**4.9×** random floor).
* **Friends Signal (Section 7):** Using a simulated friend graph parameterized by taste homophily $h \in [0, 1]$ (built strictly from training joins), adding `log(1 + friends_in_sphere)` yields a modest `+0.0%` to `+2.4%` lift on top of the full Hybrid for warm users, and larger gains at the cold-start edges (0-join users and 3-join new spheres) when friends share tastes.

---

## How to Run

The notebook is fully seeded (`SEED = 42`), requires **no GPU**, and automatically downloads `ml-latest-small.zip` from GroupLens on first run. It executes top-to-bottom in **\~3–4 minutes** on a free Colab CPU.

### Option 1: Google Colab

Upload `Dahype_Intern_Task_Neal_Kauntia.ipynb` to Google Colab and select **Runtime → Run all**.

### Option 2: Local Environment

Install the standard Python data-science stack:

```bash
pip install numpy pandas scipy scikit-learn matplotlib jupyter
```

Then launch Jupyter and run all cells:

```bash
jupyter notebook Dahype_Intern_Task_Neal_Kauntia.ipynb
```

---

## Implementation Highlights

* **From-scratch collaborative models:** `ItemKNN`, `EASE` (accelerated via the Woodbury identity on the 610×610 user matrix), and implicit `ALS` are implemented directly in NumPy/SciPy for full transparency.
* **Strict leakage hygiene:** Per-user temporal splits for train/val/test, validation-only hyperparameter and blend-weight tuning, and fixed-count early joiners (`N_EARLY = 3`) for newly launched spheres.