# 🚀 Dahype · AI/ML Intern Task

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neal-kauntia/Dahype_AI_ML_intern_task/blob/main/Dahype_Intern_Task_Neal_Kauntia.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%26%20Ridge-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**👤 Author:** Neal Kauntia  
**📓 Main Notebook:** [`Dahype_Intern_Task_Neal_Kauntia.ipynb`](https://github.com/neal-kauntia/Dahype_AI_ML_intern_task/blob/main/Dahype_Intern_Task_Neal_Kauntia.ipynb)

> [!NOTE]
> Everything is packaged into a **single, self-contained, fully seeded (`SEED = 42`) Jupyter notebook** that automatically downloads the dataset and runs top-to-bottom in ~3–4 minutes on a standard CPU or free Google Colab runtime—no GPU or external recommendation libraries required. Click the **Open in Colab** badge above to run it immediately.

---

## 📂 What's Inside

| Part | Section | Summary |
| :---: | :--- | :--- |
| **1️⃣** | **Task 1 · Twitter's "For You" Feed** | Concise breakdown of Twitter's 2023 recommendation funnel (`home-mixer`, `SimClusters`, `heavy-ranker`, and post-ranking heuristics) and how it maps to **Dahype's Circles & Spheres**. |
| **2️⃣** | **Task 2 · Sphere Recommender** | End-to-end implicit-feedback recommender on MovieLens `ml-latest-small` (movies = **spheres**, ratings = binary **joins**), covering warm ranking, cold-start users, cold-start spheres, and social signals. |
| **📎** | **Appendix · Task 1 Deep Dive** | Optional extended system design notes, `SimClusters` mathematical formulation, `heavy-ranker` engagement weights, and why Task 2 uses `EASE`/`ALS`/`Content+Ridge` over `SimClusters`. |

---

## 🏗️ System & Experiment Pipeline

```text
MovieLens ml-latest-small (610 users · 9,724 spheres · 100,836 binary joins)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│  1. HONEST TEMPORAL SPLIT (Per-User)                                  │
│     • Train: earliest 80%  │  Val: latest 15% of Train  │  Test: 20%  │
└───────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│  2. MODELS BUILT FROM SCRATCH (NumPy / SciPy) + CONTENT (sklearn)     │
│     • Baselines: Random, Popularity                                   │
│     • Collaborative: Item-kNN, EASE (Woodbury trick), Implicit ALS    │
│     • Content: Genres (IDF) + Decade + User Tags (TF-IDF) → 754 dims  │
│     • Hybrid: Per-user Z-scored blend tuned strictly on Validation    │
└───────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│  3. REAL-WORLD STRESS TESTS                                           │
│     • Cold-Start Users (0 → 50 joins): Popularity-anchored handover   │
│     • Cold-Start Spheres (0 joins): Content + Ridge → ALS space       │
│     • Social Graph (Simulated): Homophily sweep h ∈ [0, 1]            │
└───────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Task 2 · Key Results

### 🏆 Main Test Evaluation (`K = 10`, 610 users)

| Model | Recall@10 | Precision@10 | HitRate@10 | NDCG@10 | Coverage@10 | Novelty@10 | Lift vs. Pop (NDCG) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🎲 Random | 0.0010 | 0.0028 | 0.0262 | 0.0027 | 0.4678 | 8.3541 | 0.03× |
| 📈 Popularity *(baseline)* | 0.0398 | 0.0743 | 0.3869 | 0.0880 | 0.0101 | 1.5204 | 1.00× |
| 🏷️ Content *(754 dims)* | 0.0061 | 0.0123 | 0.1066 | 0.0131 | 0.1306 | 7.5200 | 0.15× |
| 🤝 Item-kNN | 0.0632 | 0.1067 | 0.5115 | 0.1207 | 0.0211 | 1.9581 | 1.37× |
| 🧮 ALS *(128 factors)* | 0.0681 | 0.1141 | 0.5344 | 0.1249 | 0.0631 | 2.4161 | 1.42× |
| ⚡ EASE *(Woodbury)* | 0.0679 | 0.1144 | 0.5377 | 0.1259 | 0.0672 | 2.4651 | 1.43× |
| **🏆 Hybrid (`EASE + Content + Pop`)** | **0.0714** | **0.1182** | **0.5656** | **0.1295** | **0.0612** | **2.4175** | **1.47×** |

> [!TIP]
> **Why Coverage Matters:** Popularity only ever recommends `~1.0%` of the catalog (~100 spheres), whereas `EASE` (`6.7%`) and `Hybrid` (`6.1%`) surface a **6× wider slice** of communities while lifting `NDCG@10` by **+47%**.

---

### 🧊 Cold-Start & 👥 Social Graph Findings

* **🆕 Brand-New Users (Section 5):**
  * With `1–5` joins, pure collaborative models underperform plain Popularity (`0.0751` NDCG@10) due to early-click noise, overtaking it around `10–20` joins.
  * A **popularity-anchored blend** (`pop_z + β · personalised`) provides a smooth handover, reaching **`0.0898`** at 20 joins and **`0.0923`** at 50 joins.
* **✨ Brand-New Spheres (Section 6):**
  * Evaluated by hiding 15% of established spheres (**547 spheres**, **12,456 joins** wiped from training).
  * Blending direct **Content match** (`0.1145`) with **Ridge-predicted ALS taste vectors** (`0.1796`) reaches **`0.2005` NDCG@10** (`69.0%` HitRate@10) vs. `0.0405` random — a **`4.95×` lift** with zero joins.
* **👥 Friends Signal (Section 7):**
  * Simulated across homophily levels `h ∈ [0.0, 1.0]` (using training joins only to prevent leakage).
  * On top of the warm Hybrid, the gain is modest (`+0.0%` to `+2.4%`, validation-tuned), while at the **cold-start edges** (0-join users and 3-join newly launched spheres), friends provide a strong lift *if* friends share tastes—and slightly hurt if `h = 0` (proving weights must be learned, not fixed).

---

## 🛠️ How to Run

### ☁️ Option 1: One-Click Google Colab (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neal-kauntia/Dahype_AI_ML_intern_task/blob/main/Dahype_Intern_Task_Neal_Kauntia.ipynb)

1. Click the **Open in Colab** badge above to launch the notebook directly from GitHub.
2. Click **Runtime → Run all**.
3. The notebook automatically downloads and extracts `ml-latest-small` and reproduces all tables and charts.

### 💻 Option 2: Local Environment

```bash
# 1. Clone the repository
git clone https://github.com/neal-kauntia/Dahype_AI_ML_intern_task.git
cd Dahype_AI_ML_intern_task

# 2. Install dependencies
pip install numpy pandas scipy scikit-learn matplotlib jupyter

# 3. Launch Jupyter Notebook
jupyter notebook Dahype_Intern_Task_Neal_Kauntia.ipynb
```

---

## 📁 Repository Structure

```text
.
├── Dahype_Intern_Task_Neal_Kauntia.ipynb   # Main submission (Task 1, Task 2, Appendix)
└── README.md                               # Project overview & results summary
```
