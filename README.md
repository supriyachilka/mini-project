<div align="center">

# 🧠 Think Twice, Pay Twice?
### Rethinking the Cost of Reasoning in LLM-Based Complaint Classification

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Model](https://img.shields.io/badge/Model-gpt--oss--120b-2F5496)
![API](https://img.shields.io/badge/API-Groq-F55036)
![Dataset](https://img.shields.io/badge/Data-CFPB%20Complaints-1B3A6B)
![Status](https://img.shields.io/badge/Status-Research%20Mini%20Project-2E9E5B)

**Does asking an AI to "think step by step" actually help it sort customer complaints, and is it worth the extra cost?**

### 🔗 [Try the Live Demo](https://mini-project-ar44bhx2v2akz8altgkysc.streamlit.app/)

</div>

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Key Findings](#-key-findings)
- [Results](#-results)
- [How It Works](#-how-it-works)
- [Dataset](#-dataset)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Live Demo App](#-live-demo-app)
- [Faithfulness Evaluation](#-faithfulness-evaluation)
- [Limitations](#-limitations)
- [Future Work](#-future-work)
- [Team](#-team)
- [References](#-references)

---

## 🔍 Overview

Businesses receive thousands of customer complaints that must be routed to the right team. Today, an LLM can do this with **no training data**, just by being given instructions (a *prompt*). But there are many ways to prompt, and techniques like **chain-of-thought** and **self-consistency** are known to help on math and coding tasks.

**This project asks whether those techniques transfer to real-world complaint classification**, holding the model fixed and changing only the prompting strategy.

We compare four strategies on **175 real consumer complaints** across **5 categories**:

| Strategy | What it does |
|---|---|
| **Zero-shot** | Direct instruction, no examples, no reasoning |
| **Few-shot** | One worked example per category shown first |
| **Chain-of-Thought (CoT)** | Model reasons briefly, then gives a final labeled answer |
| **Self-consistency** | 5 independent CoT samples, majority vote |

We measure three things:
1. 🎯 **Accuracy**: does the strategy classify better?
2. 💰 **Cost**: tokens and time per classification
3. 🔎 **Faithfulness**: are the model's explanations grounded in the complaint, or just plausible-sounding?

**Research questions**
- **RQ1:** Does CoT or self-consistency improve accuracy over zero/few-shot prompting?
- **RQ2:** Is any accuracy gain worth the extra inference cost?
- **RQ3:** Are the model's stated explanations faithful and content-grounded?

---

## ⭐ Key Findings

- 💸 **Self-consistency is the most expensive and the least accurate.** About **7x the tokens** and **5x the time** of zero-shot, yet it scored the lowest accuracy of all four strategies.
- 🥇 **Few-shot had the highest accuracy (79.4%)**, but the gap over zero-shot is **not statistically significant** (McNemar's exact test, p = 0.21, n = 175). We report it as suggestive, not conclusive.
- 🧾 **Explanations were faithful.** Reviewers agreed (96.4%) that explanations were grounded in real complaint content (mean score 2.95/3).
- 🌫️ **Many "errors" are really ambiguity.** Credit Card complaints often overlap with Credit Reporting and Bank Account categories, so some mistakes reflect blurry category boundaries rather than bad reasoning.

---

## 📊 Results

Test set: **175 complaints (35 per category)**. Model: `openai/gpt-oss-120b` via Groq.

| Condition | Accuracy | Avg. Tokens | Avg. Time (s) |
|---|:---:|:---:|:---:|
| Zero-shot | 76.0% | 218 | 2.17 |
| Few-shot | **79.4%** | 642 | 2.48 |
| Chain-of-Thought | 78.3% | 301 | 2.26 |
| Self-consistency (n=5) | 75.4% | 1,508 | 11.66 |

**Per-category performance (few-shot, best condition)**

| Category | Precision | Recall | F1 |
|---|:---:|:---:|:---:|
| Bank Account/Service | 0.76 | 0.97 | 0.85 |
| Credit Card | 1.00 | 0.51 | 0.68 |
| Credit Reporting | 0.59 | 0.86 | 0.70 |
| Debt Collection | 0.87 | 0.77 | 0.82 |
| Mortgage | 1.00 | 0.86 | 0.92 |

**Error pattern:** *Credit Reporting* acts as a partial catch-all (21 misclassifications from other categories landed there), and *Credit Card* is the weakest category by recall.

<div align="center">

![Accuracy vs Cost](assets/cost_accuracy_chart.png)
*Figure 1. Accuracy vs. average token cost. Self-consistency spends the most and scores the lowest.*

![Confusion Matrix](assets/confusion_matrix_fewshot.png)
*Figure 2. Confusion matrix for few-shot prompting (rows: true label, columns: predicted).*

</div>

---

## ⚙️ How It Works

```
 CFPB Complaints  ──►  Cleaning & Category Mapping  ──►  Balanced Sampling
 (raw narratives)       (length 20-500 chars,             (20 design + 175 test,
                         5 merged categories)              35 per category)
                                                                 │
                                                                 ▼
  Faithfulness Review  ◄──  Accuracy / Cost / Time  ◄──  4 Prompting Conditions
  (2 reviewer groups,        logging per call             on openai/gpt-oss-120b
   28 sampled cases)                                       (Groq API)
```

**Five categories used:** Bank Account/Service · Credit Card · Credit Reporting · Debt Collection · Mortgage

The 20-complaint **prompt-design set** was used only to build and refine prompts. The **175-complaint test set** was never inspected during prompt design.

---

## 🗂️ Dataset

- **Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) (US government open data), accessed via a Kaggle mirror (`selener/consumer-complaint-database`).
- **Filtering:** complaints with a narrative of 20-500 characters.
- **Label merging:** historical CFPB product names were consolidated (e.g., "Credit reporting" and "Credit reporting, credit repair services, or other personal consumer reports" become *Credit Reporting*).
- **Splits** (fixed seed `42` for reproducibility): `prompt_design_set.csv` (20 rows) and `test_set.csv` (175 rows).

The raw CFPB file is large and not included here. Download it from the source above if you want to rebuild the splits.

---

## 📁 Repository Structure

This project is split across **two repositories**:

| Repository | What it contains |
|---|---|
| **[`mini-project`](https://github.com/supriyachilka/mini-project)** (this repo) | README, the Streamlit demo app (`app.py`), `requirements.txt`, and figures |
| **[`ml`](https://github.com/supriyachilka/ml)** | Google Colab notebooks, the data splits, and the experiment results |

**This repo (`mini-project`)**
```
.
├── README.md
├── app.py                 # Streamlit demo app
├── requirements.txt       # streamlit, openai
└── assets/
    ├── cost_accuracy_chart.png
    └── confusion_matrix_fewshot.png
```

**Experiments repo (`ml`)**
```
.
├── Phase1_2_Data_and_Baseline.ipynb   # data prep, 4 classifiers, experiment loop
├── prompt_design_set.csv
├── test_set.csv
└── test_set_all_conditions_results.csv
```

---

## 🚀 Getting Started

### 1. Clone the repo(s)
For the demo app:
```bash
git clone https://github.com/supriyachilka/mini-project.git
cd mini-project
```
For the notebooks, data and results:
```bash
git clone https://github.com/supriyachilka/ml.git
```

### 2. Install dependencies (demo app)
```bash
pip install -r requirements.txt
```

### 3. Get a free Groq API key
Create one at [console.groq.com](https://console.groq.com). No credit card is needed.

> ⚠️ **Never commit your API key.** In Colab use the *Secrets* panel (🔑 icon). Locally, use a `.env` file and add it to `.gitignore`.

### 4. Reproduce the experiments (Google Colab)
1. From the [`ml`](https://github.com/supriyachilka/ml) repo, open `Phase1_2_Data_and_Baseline.ipynb` in Colab.
2. Upload `prompt_design_set.csv` and `test_set.csv` from the same repo.
3. Add your key as a secret, then run the cells top to bottom.
4. The full run makes roughly **1,400 API calls**. On the free tier you may hit the daily token limit, so the loop saves progress every 20 rows and can resume.

> Model names on hosted APIs change often. If a model is retired, update the single `MODEL_NAME` variable.

---

## 🖥️ Live Demo App

👉 **[Open the app](https://mini-project-ar44bhx2v2akz8altgkysc.streamlit.app/)**

Paste a complaint, pick a prompting strategy, and see:
- the predicted category
- time and tokens used
- the model's explanation (CoT / self-consistency)
- the vote breakdown (self-consistency)
- an approximate automated groundedness signal

The demo asks for **your own free Groq API key** in the sidebar. Keys are used only in your session and are not stored.

**Run locally**
```bash
streamlit run app.py
```

---

## 🔎 Faithfulness Evaluation

A sample of **28 chain-of-thought explanations** was rated on:

- **Groundedness (1-3):** does the explanation reference real, specific content from the complaint?
- **Category ambiguity (misclassified cases only):** could a reasonable person defend either the true or the predicted category?

| Measure | Agreement |
|---|:---:|
| Groundedness | **96.4%** |
| Category ambiguity (18 misclassified cases) | **77.8%** |

The first-pass review was done jointly by two reviewers, then compared against one fully independent reviewer. Agreement figures should be read with that protocol in mind.

---

## ⚠️ Limitations

- One model (`openai/gpt-oss-120b`) and one provider (Groq) were tested.
- Modest sample sizes (175 test complaints, 28 faithfulness cases).
- The few-shot vs zero-shot accuracy gap did not reach statistical significance.
- Faithfulness first-pass ratings were joint rather than fully independent.
- Dataset is limited to English, US financial complaints.
- Hosted model versions change quickly, which affects exact reproducibility.

## 🔭 Future Work

- Replicate across multiple model families and providers.
- Larger test sets with enough statistical power.
- Fully independent multi-rater faithfulness protocol.
- Cost-aware routing that picks a prompting strategy per complaint.

---

## 👥 Team

| Name | Role |
|---|---|
| **Chilka Supriya** | Team Leader |
| **Devkar Dhanashri** | Team member |
| **Gaikwad Siddhi** | Team member |
| **Prof. Pranjali Bahalkar** | Project guide |

*Nutan Maharashtra Institute of Engineering and Technology, Pune, India*

---

## 📚 References

1. K. I. Roumeliotis, N. D. Tselikas, and D. K. Nasiopoulos, "Think Before You Classify: The Rise of Reasoning Large Language Models for Consumer Complaint Detection and Classification," *Electronics*, vol. 14, no. 6, p. 1070, 2025. https://doi.org/10.3390/electronics14061070
2. J. Chua et al., "Bias-Augmented Consistency Training Reduces Biased Reasoning in Chain-of-Thought," arXiv:2403.05518, 2024.
3. J. Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models," *NeurIPS*, 2022.
4. X. Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models," *ICLR*, 2023.
5. Consumer Financial Protection Bureau, "Consumer Complaint Database."

---

<div align="center">

⭐ If you found this useful, consider starring the repo.

</div>
