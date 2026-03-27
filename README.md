# 🎬 Hybrid Movie Recommendation System

A movie recommendation system that combines **Content-Based Filtering** and **Collaborative Filtering (SVD)** to deliver personalised movie suggestions. Built with Python and deployed as an interactive **Streamlit** web app.

---

## 📌 Overview

This project uses the **TMDB Movies Metadata** dataset to recommend movies based on both:
- **Content similarity** — genres, cast, keywords, and plot overviews (via TF-IDF and cosine similarity)
- **User preferences** — personalised predicted ratings using SVD matrix factorisation (via the `Surprise` library)

The hybrid approach picks the top-K most similar movies to a selected title, then re-ranks them using predicted ratings for a specific user, combining the strengths of both techniques.

---

## 🗂️ Project Structure

```
├── movie_updated.ipynb     # Full ML pipeline: EDA → preprocessing → modelling → artifact export
├── app.py                  # Streamlit web application
├── artifacts/
│   ├── smd.pkl             # Filtered movie metadata DataFrame
│   ├── indices.pkl         # Title → index mapping
│   ├── indices_map.pkl     # TMDB ID → MovieLens ID mapping
│   ├── svd.pkl             # Trained Surprise SVD model
│   └── cosine_sim.pkl      # Precomputed cosine similarity matrix
└── README.md
```

---

## 🔧 Pipeline (Notebook)

The notebook walks through the following stages:

| Step | Description |
|------|-------------|
| 1. Data Loading | Load TMDB movies metadata (45,466 rows × 24 columns) |
| 2. EDA | Shape, dtypes, and distribution of key numerical features |
| 3. Data Cleaning | Type conversion, drop high-null columns, fill missing values (median/mode) |
| 4. Simple Recommender | IMDB-style weighted rating formula (Bayesian average) |
| 5. Content-Based Filtering | TF-IDF on overviews + cosine similarity |
| 6. Metadata Enhancement | Parse genres, cast, crew, and keywords from JSON-like strings |
| 7. NLP Feature Engineering | Stemming, lemmatization, and `CountVectorizer` on combined metadata |
| 8. Collaborative Filtering | SVD model trained on MovieLens user ratings via `Surprise` |
| 9. Hybrid Recommender | Top-K content candidates re-ranked by SVD predicted rating |
| 10. Artifact Export | All model components serialised to `artifacts/` via `pickle` |

---

## 🧠 How the Hybrid Recommender Works

```
Input: user_id + movie title
        │
        ▼
Content-Based: find top-K=25 similar movies using cosine similarity
        │
        ▼
Collaborative: predict rating for each candidate using trained SVD
        │
        ▼
Output: top-N=10 movies ranked by predicted rating
```

---

## 🚀 Running the App

### 1. Clone the repository

```bash
git clone https://github.com/SujithKumar01/Movie-Recommendation-System.git
cd Movie-Recommendation-System
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate artifacts (run the notebook first)

Open and run `movie_updated.ipynb` end-to-end. This will populate the `artifacts/` folder with all required `.pkl` files.

> ⚠️ The `artifacts/` folder is required for the app to run. Make sure you run the notebook before launching the app.

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
nltk
scikit-surprise
streamlit
```

Install all at once:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn nltk scikit-surprise streamlit
```

You may also need to download NLTK data:

```python
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
```

---

## 🖥️ App Usage

1. Enter a **User ID** (integer, e.g. `1`)
2. Select a **movie title** from the dropdown
3. Click **Recommend**
4. Get a ranked table of 10 personalised movie recommendations

---

## 📊 Dataset

- **Source:** [TMDB Movies Metadata](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) (Kaggle)
- **Size:** ~45,000 movies
- **Key fields used:** `title`, `genres`, `cast`, `crew`, `keywords`, `overview`, `vote_average`, `vote_count`, `release_date`

---

## 🏗️ Tech Stack

| Component | Library |
|-----------|---------|
| Data manipulation | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| NLP / Vectorisation | `scikit-learn`, `nltk` |
| Collaborative Filtering | `scikit-surprise` (SVD) |
| Web App | `streamlit` |
| Serialisation | `pickle` |

---

## 📁 Artifacts Reference

| File | Description |
|------|-------------|
| `smd.pkl` | Filtered movie metadata DataFrame used for display and lookup |
| `indices.pkl` | Maps movie title → DataFrame index |
| `indices_map.pkl` | Maps TMDB ID → MovieLens `movieId` for SVD prediction |
| `svd.pkl` | Trained SVD collaborative filtering model |
| `cosine_sim.pkl` | Precomputed movie-to-movie cosine similarity matrix |

---

## 🙋 Author

**Sujith Kumar Thangella**  
Junior ML Engineer | Data Science Student, Berlin  
[LinkedIn](https://www.linkedin.com/in/thangella-sujith-kumar/) 
