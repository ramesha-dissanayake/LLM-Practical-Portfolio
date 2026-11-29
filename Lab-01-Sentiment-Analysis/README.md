# Lab 01 — Sentiment Analysis Using Traditional Machine Learning

**Module:** PUSL3205 — Large Language Models and Generative AI  
**Practical:** Lab Sheet 1 — Sentiment Analysis Using Traditional Machine Learning

## Objective

Practise fundamental natural language processing (NLP) techniques by preparing text, converting it into numerical features, training sentiment classifiers, and evaluating their predictions.

## Dataset

**Source:** [UCI Machine Learning Repository — Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences)  
**File used:** [`data/imdb_labelled.txt`](data/imdb_labelled.txt)

The source collection includes IMDb, Amazon and Yelp reviews. Following the lecturer's guidance during the lab, this exercise uses **only the IMDb subset**. The notebook analyses **748 reviews**: 386 positive (label `1`) and 362 negative (label `0`).

## Files

| Path | Purpose |
|---|---|
| [`Sentiment_Analysis_Lab01.ipynb`](Sentiment_Analysis_Lab01.ipynb) | Implementation, explanations, outputs, visualisations and evaluation |
| [`data/imdb_labelled.txt`](data/imdb_labelled.txt) | Local IMDb review dataset |
| `README.md` | Lab overview, findings, execution instructions and reflection |

The notebook's saved outputs and graphs provide the practical evidence; therefore separate screenshots are not included for this lab.

## Tasks and Implementation

The notebook follows the eight tasks in the lab sheet:

1. **Load and inspect:** Read the labelled IMDb reviews and inspect their structure and class distribution.
2. **Preprocess:** Convert text to lowercase, remove punctuation and extra spaces, and remove selected stopwords while retaining key negation terms.
3. **Explore:** Compare positive and negative examples; count and visualise frequent words.
4. **Split:** Create a reproducible, stratified 80/20 training–testing split.
5. **Vectorise:** Use `CountVectorizer` to create Bag-of-Words features, fitting the vocabulary only on training data.
6. **Train:** Fit Logistic Regression and linear-kernel SVM classifiers.
7. **Evaluate:** Report accuracy, precision, recall and F1-score; compare models using charts, confusion matrices and selected errors.
8. **Predict:** Test both classifiers on new positive, negative and mixed-sentiment reviews.

**Additional in-class experiments:** Following the instructions during lecture, the notebook also trains an **LSTM** and a **1D CNN** using tokenised, padded sequences and trainable word embeddings. A separate validation set and early stopping are used to monitor training, followed by evaluation on the same 150-review test set.

## Results and Evidence

All four models were evaluated on **150 held-out test reviews**.

| Model | Test accuracy |
|---|---:|
| Logistic Regression | 75.33% |
| SVM (linear kernel) | 71.33% |
| **LSTM** | **76.00%** |
| CNN (1D) | 74.67% |

The notebook contains the classification metrics, confusion matrices for the traditional classifiers, training/validation curves for the neural networks, and a final four-model accuracy chart.

## Observations and Reflection

- **Traditional ML remained competitive:** Logistic Regression performed almost as well as LSTM, despite being simpler.
- **Overfitting appeared in deep learning:** LSTM and CNN training accuracy approached 99%, while validation performance remained much lower. Limited training data likely contributed.
- **Preprocessing has trade-offs:** Removing punctuation and numbers can also remove useful sentiment cues; for example, a review containing only `10/10` loses its information.
- **The comparison has limits:** Traditional models trained on 598 reviews, while LSTM and CNN trained on 478 reviews with 120 reserved for validation. They share the same test set, but their training conditions are not identical.

## Learning Outcomes

This lab developed practical skills in text cleaning, stopword handling, exploratory NLP analysis, Bag-of-Words vectorisation, supervised classification, evaluation metrics, and interpreting model errors. The additional experiments introduced tokenisation, embeddings, sequence models, CNNs, validation curves and early stopping. A key lesson was that increased model complexity does not guarantee better results, particularly on small datasets.

## How to Run

1. Download or clone the portfolio and open the `Lab-01-Sentiment-Analysis` folder in VS Code.
2. Ensure `Sentiment_Analysis_Lab01.ipynb` and `data/imdb_labelled.txt` are in the paths shown above.
3. Select a Python environment with the required packages. You can install the main dependencies using:

   ```bash
   python -m pip install pandas nltk scikit-learn matplotlib tensorflow notebook
   ```

4. Open the notebook and run its cells in order. Run it with **`Lab-01-Sentiment-Analysis` as the working directory** so `data/imdb_labelled.txt` resolves correctly. An internet connection may be needed for NLTK's initial stopword download.

Results can vary slightly across library versions and training runs.

