# SmartFeedback AI -- Student Feedback Analyzer

An NLP and Machine Learning-based project that analyzes student feedback
to identify sentiment, extract important keywords, discover common
topics, and generate concise summaries.

## Project Overview

SmartFeedback AI helps educational institutions understand student
feedback using Natural Language Processing (NLP) and Machine Learning.

It analyzes feedback about teaching quality, infrastructure, curriculum,
placements, examinations, and administration.

## Features

-   **Text Preprocessing:** Text normalization, tokenization, stopword
    removal, and stemming.
-   **Sentiment Analysis:** Classifies feedback into positive, negative,
    and neutral categories.
-   **Keyword Extraction:** Extracts important words and phrases using
    TF-IDF.
-   **Topic Modeling:** Discovers common feedback themes using Latent
    Dirichlet Allocation (LDA).
-   **Text Summarization:** Generates extractive summaries using
    TF-IDF-based ranking.
-   **Dataset Preparation:** Validates, cleans, and prepares feedback
    data.
-   **Model Evaluation:** Evaluates the sentiment classifier using
    accuracy, classification reports, and confusion matrices.
-   **Integration Testing:** Tests the complete NLP analysis pipeline.

## Technology Stack

  Category               Technologies
  ---------------------- -----------------------------------
  Programming Language   Python 3.10
  NLP                    NLTK, Scikit-learn
  Machine Learning       Logistic Regression
  Feature Extraction     TF-IDF, CountVectorizer
  Topic Modeling         Latent Dirichlet Allocation (LDA)
  Data Processing        Pandas, NumPy
  Visualization          Matplotlib, Seaborn, WordCloud
  Model Storage          Joblib
  Web Framework          Flask

## Project Structure

``` text
SmartFeedback-AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/
│   ├── student_feedback.csv
│   └── processed_feedback.csv
├── models/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── sentiment.py
│   ├── keyword_extraction.py
│   ├── topic_modeling.py
│   ├── summarizer.py
│   └── integration_test.py
├── templates/
├── static/
├── uploads/
└── outputs/
    └── reports/
```

## Installation and Setup

### 1. Clone the repository

``` bash
git clone https://github.com/SANJIVANEE2903/SmartFeedback-AI.git
cd SmartFeedback-AI
```

### 2. Create a virtual environment

``` bash
python -m venv venv
```

Activate it on Windows PowerShell:

``` powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

## Execution Guide

Run the following commands from the project root directory.

### Step 1: Prepare the dataset

``` bash
python -m src.prepare_data
```

### Step 2: Train the sentiment model

``` bash
python -m src.train_model
```

The trained model is saved at `models/sentiment_model.pkl`.

### Step 3: Test individual modules

``` bash
python -m src.preprocessing
python -m src.sentiment
python -m src.keyword_extraction
python -m src.topic_modeling
python -m src.summarizer
```

### Step 4: Run integration testing

``` bash
python -m src.integration_test
```

## Machine Learning Approach

### Sentiment Classification

The project uses a Scikit-learn Pipeline consisting of:

1.  TF-IDF vectorization with unigrams and bigrams.
2.  Logistic Regression classification.
3.  Probability-based confidence scores.
4.  Classification reports and confusion matrices for evaluation.

### Keyword Extraction

TF-IDF scores identify important terms and phrases across student
feedback.

### Topic Modeling

Latent Dirichlet Allocation (LDA) identifies recurring themes in the
feedback dataset.

### Text Summarization

Extractive summarization ranks individual feedback records using TF-IDF
importance and similarity scores, then selects the most informative
records.

## Dataset

The demonstration dataset contains 60 synthetic student feedback
records:

-   20 positive
-   20 negative
-   20 neutral

The records cover teaching, infrastructure, curriculum, placement,
administration, and examinations.

**Note:** These are synthetic examples created for development and
testing. They are not actual student survey responses.

## Model Evaluation

Initial sentiment classification evaluation:

  Metric                        Result
  ----------------------- ------------
  Dataset size              60 records
  Training records                  48
  Testing records                   12
  Initial test accuracy         33.33%

The initial result indicates that the sentiment classifier requires
further improvement.

The dataset is small and synthetic, so this result should not be
interpreted as evidence of real-world performance. A larger, diverse,
human-labelled dataset and more extensive evaluation are required.

## Future Enhancements

-   Professional interactive Flask dashboard.
-   CSV upload and batch feedback analysis.
-   Interactive sentiment visualizations.
-   Word cloud generation.
-   Downloadable analysis reports.
-   Larger real-world student feedback dataset.
-   Improved sentiment classification performance.
-   Feedback filtering by category and sentiment.

## Current Development Status

-   Phase 1: Project setup and environment configuration.
-   Phase 2: Dataset preparation and NLP preprocessing.
-   Phase 3: Sentiment classification, keyword extraction, topic
    modeling, summarization, and integration testing.

## Author

**Sanjivanee Todakar**

B.Tech -- Artificial Intelligence and Data Science

GitHub: [SANJIVANEE2903](https://github.com/SANJIVANEE2903)

## License

This project is developed for educational and academic purposes.
