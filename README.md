# 🧠 HireSense.ai — Job Posting NLP Pipeline
**Role:** Data Engineering Intern | **Duration:** May 2025 – July 2025

---

## 📌 Project Overview

A high-throughput NLP pipeline built to classify and process **2 million+ job postings** at scale. The system extracts meaningful signals from raw job descriptions using machine learning, enabling HireSense.ai to power intelligent job matching and labor market analytics.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION LAYER                     │
│   Raw Job Postings (CSV/JSON) → Schema Validator → Staging      │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                      PREPROCESSING LAYER                        │
│   Text Cleaning → Tokenization → Stop Word Removal → Normalization│
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                   FEATURE ENGINEERING LAYER                     │
│        TF-IDF Vectorizer with N-gram Features (1,2,3-grams)     │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                       ML INFERENCE LAYER                        │
│             LinearSVC Model → Label Prediction → Confidence      │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                      OUTPUT / STORAGE LAYER                     │
│     Pandas DataFrame → PyArrow Schema → Parquet File Output     │
└─────────────────────────────────────────────────────────────────┘
```

---

## ⚙️ Current Pipeline

### 1. Data Ingestion
- Loads raw job postings from flat files (CSV/JSON) in batch
- Validates incoming data against a predefined schema before any processing
- Rejects or flags malformed records to ensure 100% schema compliance downstream

### 2. Text Preprocessing
- Lowercasing, punctuation stripping, and whitespace normalization
- Removal of HTML artifacts and special characters from scraped postings
- Tokenization and stop-word filtering tailored for job description language

### 3. Feature Engineering — TF-IDF + N-grams
- Applies **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization
- Uses **unigram, bigram, and trigram** features to capture both individual keywords and multi-word domain phrases (e.g., "machine learning", "product manager")
- Sparse matrix representation to keep memory footprint manageable at 2M+ rows

### 4. ML Inference — LinearSVC
- Trained **LinearSVC** (Linear Support Vector Classifier) model loaded from disk
- Performs batch classification of job postings into categories (e.g., job role, industry, seniority)
- LinearSVC chosen for its speed and strong performance on high-dimensional sparse text data

### 5. Output Serialization
- Results written to **Parquet** format using **PyArrow**
- Schema enforced at write time — no silent type mismatches
- Columnar storage enables fast downstream querying and analytics

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
|---|---|
| **Language** | Python 3.10+ |
| **ML / NLP** | scikit-learn (LinearSVC, TfidfVectorizer), NLTK |
| **Data Processing** | Pandas, NumPy |
| **Serialization** | PyArrow, Parquet |
| **Model Persistence** | joblib / pickle |
| **Dev Environment** | Jupyter Notebooks, VS Code |
| **Version Control** | Git |

---

## 🌟 My Major Contributions

### ① Built the End-to-End NLP Pipeline
Designed and implemented the full pipeline from raw data ingestion to classified Parquet output — including preprocessing, vectorization, inference, and schema-validated serialization.

### ② LinearSVC + TF-IDF N-gram Model Integration
Integrated a production-ready LinearSVC classifier with TF-IDF n-gram features. Selected this architecture after benchmarking against alternatives (Logistic Regression, Naive Bayes) for optimal speed-accuracy tradeoff on sparse text at scale.

### ③ 50K+ Rows/Min Inference Throughput Optimization
Identified and resolved performance bottlenecks:
- Replaced row-wise iteration with **vectorized pandas operations**
- Switched serialization from CSV to **Parquet via PyArrow** — dramatically cutting I/O time
- Batched inference calls to minimize per-sample overhead
- Result: **50,000+ rows processed per minute**

### ④ 100% Schema Compliance
Implemented PyArrow schema enforcement at the output stage, catching type mismatches, missing columns, and null violations before data reached downstream consumers. Zero schema violations in production runs.

### ⑤ Processed 2M+ Job Postings
Successfully ran the pipeline end-to-end across the full dataset of 2 million job postings within the internship period.

---

## 📂 Project Structure

```
hiresense-nlp-pipeline/
│
├── data/
│   ├── raw/                  # Raw job posting files (CSV/JSON)
│   ├── processed/            # Cleaned intermediate data
│   └── output/               # Final Parquet files
│
├── models/
│   ├── tfidf_vectorizer.pkl  # Saved TF-IDF vectorizer
│   └── linearsvc_model.pkl   # Trained LinearSVC model
│
├── src/
│   ├── ingest.py             # Data loading & schema validation
│   ├── preprocess.py         # Text cleaning & normalization
│   ├── features.py           # TF-IDF vectorization
│   ├── inference.py          # Model loading & batch prediction
│   └── serialize.py          # PyArrow / Parquet output
│
├── notebooks/
│   ├── EDA.ipynb             # Exploratory data analysis
│   └── model_eval.ipynb      # Model benchmarking
│
├── requirements.txt
└── README.md
```

---

## ⚡ Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python src/ingest.py --input data/raw/job_postings.csv
python src/preprocess.py
python src/inference.py --model models/linearsvc_model.pkl
python src/serialize.py --output data/output/results.parquet
```

---

## 📊 Performance Metrics

| Metric | Value |
|---|---|
| Total Records Processed | 2,000,000+ |
| Inference Throughput | 50,000+ rows/min |
| Schema Compliance Rate | 100% |
| Vectorizer | TF-IDF (1,2,3-grams) |
| Classifier | LinearSVC |

---

## ⚠️ Limitations

- **Static Model** — The LinearSVC model is trained offline. It does not adapt to new job market terminology or emerging roles without manual retraining.
- **English-Only** — The TF-IDF pipeline and preprocessing are optimized for English job postings. Multilingual postings are either dropped or misclassified.
- **No Contextual Embeddings** — TF-IDF treats words as independent features and misses semantic meaning. "Software Engineer" and "SWE" may not be linked without explicit feature engineering.
- **Single-Label Classification** — The current pipeline assigns one label per posting. Many real job descriptions span multiple roles or categories.
- **Schema Rigidity** — PyArrow schema enforcement rejects records that don't match the schema, which can cause data loss if upstream formats change unexpectedly.
- **No Real-Time Processing** — The pipeline is batch-only. There is no streaming or near-real-time inference capability.
- **Memory Constraints** — The TF-IDF sparse matrix for 2M+ rows can exceed RAM limits on smaller machines without chunked processing.

---

## 🚀 Future Improvements

- **Transformer-based Embeddings** — Replace TF-IDF with sentence-level embeddings (e.g., `sentence-transformers`, `BGE`, or `OpenAI embeddings`) for richer semantic understanding.
- **Multi-label Classification** — Support multiple category labels per job posting using multi-output classifiers or threshold-based sigmoid outputs.
- **Streaming Pipeline** — Migrate to Apache Kafka + Flink or Spark Streaming for real-time inference on incoming job postings.
- **Multilingual Support** — Add language detection and multilingual NLP models (e.g., `multilingual-e5`) to handle non-English postings.
- **Active Learning Loop** — Build a feedback mechanism where model-uncertain predictions are flagged for human review and fed back into retraining.
- **MLflow / Experiment Tracking** — Integrate MLflow or Weights & Biases for model versioning, experiment tracking, and reproducibility.
- **Automated Retraining** — Schedule periodic model retraining with fresh data using Airflow or Prefect DAGs.
- **Data Quality Monitoring** — Add Great Expectations or Soda checks for ongoing data drift and schema monitoring in production.
- **Distributed Processing** — Move heavy batch workloads to PySpark for horizontal scalability beyond single-machine limits.

---

df["text"] = df["job_title"] + " " + df["description"]
```

Then this combined text becomes the input to TF-IDF.

---

## Phase 3 — How TF-IDF builds the vocabulary

After seeing all training data, TF-IDF builds a **master vocabulary** of every meaningful word/phrase across all postings:
```
Vocabulary (50,000+ terms):
─────────────────────────────────────────
Index 0    → "python"
Index 1    → "etl pipeline"
Index 2    → "react"
Index 3    → "google ads"
Index 4    → "tensorflow"
Index 5    → "sql"
Index 6    → "seo campaigns"
...
Index 49999 → "stakeholder management"
─────────────────────────────────────────
```

Each job posting becomes a **vector** — a row of 50,000 numbers showing how important each vocabulary term is in that posting.
```
"Sr. Data Engineer - Build ETL pipelines, Python, Spark"

Vector:
[python:0.54, etl pipeline:0.81, react:0.0, google ads:0.0, 
 tensorflow:0.0, sql:0.63, seo:0.0, .... ]
```

---

## Phase 4 — LinearSVC learns the boundaries

Now LinearSVC sees thousands of these vectors with their labels and learns weights:
```
For "Data Engineering" boundary, it learns:

STRONG POSITIVE words (push toward Data Engineering):
  "etl"           → +2.4
  "pipeline"      → +2.1
  "spark"         → +1.9
  "data warehouse"→ +1.8
  "sql"           → +1.6
  "airflow"       → +1.7

STRONG NEGATIVE words (push away from Data Engineering):
  "google ads"    → -2.8
  "react"         → -2.1
  "javascript"    → -1.9
  "campaign"      → -2.5
  "photoshop"     → -1.4
```

It learns **separate boundaries** for every job family simultaneously.

---

## Phase 5 — Predicting a new unseen job posting

Now a brand new raw job posting comes in:
```
Input:
  title:       "Data Pipeline Engineer"
  description: "Design and maintain ETL workflows using 
                Apache Airflow, Python, and Spark. Work 
                with large datasets in AWS S3."
```

**Step 1** — Concatenate and clean:
```
text = "data pipeline engineer design maintain etl workflows 
        apache airflow python spark large datasets aws s3"
```

**Step 2** — Convert to TF-IDF vector using the SAME vocabulary from training:
```
python       → 0.54
etl          → 0.81
airflow      → 0.76
spark        → 0.69
react        → 0.0   (not present)
google ads   → 0.0   (not present)
...
```

**Step 3** — Multiply by learned weights and sum for EACH job family:
```
Score for "Data Engineering":
  (0.54 × 2.1) + (0.81 × 2.4) + (0.76 × 1.7) + (0.69 × 1.9) + ...
  = 1.13 + 1.94 + 1.29 + 1.31 + ...
  = 2.91  ✅ highest

Score for "Software Engineering":
  = 1.33

Score for "Marketing":
  = -0.85

Score for "Machine Learning":
  = 2.74
```

**Step 4** — Pick the highest score:
```
Winner → "Data Engineering"  (score: 2.91)
```

---

## The Key Insight

The model never actually "understands" what a Data Engineer is. It just learned that **certain words co-occur heavily with that label** in training data, and any new posting with similar words gets pulled toward that label.
```
Training taught it:
  etl + pipeline + airflow + spark → Data Engineering
  react + node + REST + frontend   → Software Engineering
  ads + SEO + campaign + brand     → Marketing

## 👤 Author

**[Your Name]**  
Data Engineering Intern @ HireSense.ai | May 2025 – July 2025  
[LinkedIn](#) · [GitHub](#)

---

*Built with ❤️ to make job matching smarter, faster, and more scalable.*
