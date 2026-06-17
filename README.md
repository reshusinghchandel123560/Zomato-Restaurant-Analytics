# 🍽️ Zomato Restaurant Analytics & Recommendation System

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![ML](https://img.shields.io/badge/ML-Sklearn-green?logo=scikit-learn)
![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%7C%20NLTK-purple)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A full-stack data science project performing **Exploratory Data Analysis**, **Sentiment Analysis**, **Rating Prediction**, and **Restaurant Recommendation** on Zomato's Hyderabad restaurant dataset.

---

## 📌 Problem Statement

Zomato users are overwhelmed by hundreds of restaurant options with inconsistent reviews. This project extracts actionable insights from 10,000+ customer reviews to:
1. Automatically classify review sentiment (Positive / Neutral / Negative)
2. Predict restaurant ratings from textual + structured features
3. Recommend similar restaurants using a content-based approach

---

## 🗂️ Project Structure

```
zomato_project/
│
├── data/
│   ├── restaurant_metadata.csv       # 105 restaurants — cost, cuisines, timings
│   └── restaurant_reviews.csv        # 10,000 reviews — ratings, text, timestamps
│
├── notebooks/
│   └── Zomato_Restaurant_Analytics.ipynb   # Complete end-to-end notebook
│
├── outputs/                          # All saved charts (auto-generated)
│   ├── 01_rating_distribution.png
│   ├── 02_top_restaurants.png
│   ├── 03_popular_cuisines.png
│   ├── 04_price_vs_rating.png
│   ├── 05_reviews_over_time.png
│   ├── 06_sentiment_by_cost.png
│   ├── 07_volume_vs_rating.png
│   ├── 08_wordclouds.png
│   ├── 09_correlation_heatmap.png
│   ├── 10_pictures_vs_rating.png
│   ├── 11_sentiment_model.png
│   ├── 12_sentiment_top_words.png
│   ├── 13_rating_prediction.png
│   └── 14_recommendations.png
│
├── src/
│   └── utils.py                      # Reusable helper functions
│
├── requirements.txt                  # All dependencies
├── .gitignore
└── README.md
```

---

## 📊 Dataset

| File | Rows | Columns | Key Fields |
|---|---|---|---|
| `restaurant_metadata.csv` | 105 | 6 | Name, Cost, Cuisines, Collections, Timings |
| `restaurant_reviews.csv` | 10,000 | 7 | Restaurant, Review, Rating, Time, Pictures |

**Source:** Zomato Hyderabad restaurant data (scraped dataset)  
**City:** Hyderabad, India  
**Restaurants:** 100–105 unique restaurants with up to ~100 reviews each

---

## 🔬 Methodology

```
Raw Data → Cleaning → Feature Engineering → EDA → NLP Preprocessing
    → Sentiment Analysis → Rating Prediction → Recommendation → Insights
```

### Data Cleaning
- Dropped 36 duplicate rows and 38 scraping-artifact rows
- Converted `Cost` from string `"1,300"` → integer `1300`
- Fixed `Rating` column: cast to float, mapped `"Like"` → `4.0`
- Parsed `Time` → datetime features (year, month, hour)
- Extracted `reviewer_reviews` and `reviewer_followers` from `Metadata`

### Feature Engineering
- `cost_band` — Budget / Mid-Range / Premium / Luxury
- `review_length` — character count of review text
- `reviewer_credibility` — weighted score of reviews + followers
- `has_pictures` — binary flag
- `sentiment` — Positive / Neutral / Negative (from rating)
- Restaurant-level aggregates: avg_rating, pct_positive, total_reviews

---

## 📈 EDA Highlights (10 Charts)

| Chart | Key Insight |
|---|---|
| Rating Distribution | 5★ dominates (38%); classic positive bias |
| Top Restaurants | High ratings cluster in ₹800–₹1200 range |
| Popular Cuisines | North Indian & Chinese most common |
| Price vs Rating | Correlation = ~0.05; price ≠ quality |
| Reviews Over Time | Evening peak (8–10 PM) after dinner |
| Sentiment by Cost Band | Luxury restaurants slightly more positive |
| Volume vs Rating | High volume ≠ high rating |
| Word Clouds | Positive: ambience, service; Negative: wait, quality |
| Correlation Heatmap | reviewer_reviews & followers are correlated |
| Pictures vs Rating | Photo-uploaders rate higher on average |

---

## 🤖 Machine Learning Models

### Model 1 — Sentiment Analysis
| Model | Accuracy | F1 (Weighted) |
|---|---|---|
| Logistic Regression | ~0.83 | ~0.82 |
| Naive Bayes | ~0.79 | ~0.78 |
| Random Forest | ~0.80 | ~0.79 |

**Best:** Logistic Regression with TF-IDF (unigrams + bigrams, 10k features)

### Model 2 — Rating Prediction
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Ridge Regression | ~1.10 | ~0.85 | ~0.20 |
| Gradient Boosting | ~1.05 | ~0.80 | ~0.25 |

**Features:** Cost, Pictures, review length, reviewer credibility, time features + TF-IDF 500

### Model 3 — Content-Based Recommendation
- **Method:** Cosine Similarity on cuisine multi-hot + normalised Cost + sentiment score
- **Output:** Top-N most similar restaurants with similarity scores
- **Coverage:** 100 restaurants indexed

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/zomato-restaurant-analytics.git
cd zomato-restaurant-analytics
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the notebook
```bash
jupyter notebook notebooks/Zomato_Restaurant_Analytics.ipynb
```

> **Note:** Run all cells top to bottom. The notebook saves all charts to `outputs/` automatically.

---

## 📦 Requirements

See `requirements.txt`. Core dependencies:
- `pandas`, `numpy` — data processing
- `matplotlib`, `seaborn`, `wordcloud` — visualisation
- `scikit-learn` — ML models
- `nltk` — NLP preprocessing
- `scipy` — sparse matrix operations

---

## 🔮 Future Scope

- [ ] Collaborative filtering using user-item rating matrix
- [ ] BERT/DistilBERT fine-tuning for improved sentiment
- [ ] Geospatial visualisation with restaurant coordinates
- [ ] Flask REST API to serve recommendations
- [ ] Streamlit dashboard for interactive exploration
- [ ] Monthly rating trend tracking per restaurant

---

## 📝 License

This project is for educational purposes. Dataset belongs to Zomato.

---

## 👤 Author

Built as a final-year AIML/Data Science project.  
Feel free to fork, star ⭐, and open issues!
