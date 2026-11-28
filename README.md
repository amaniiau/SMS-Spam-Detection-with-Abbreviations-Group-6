# SMS Spam Detection in Messages Containing Abbreviations

**Natural Language Processing (NLP) Course Project — Group 6 (Section 7FA1)**  
College of Computer Science and Information Technology, Imam Abdulrahman Bin Faisal University (IAU)  
**Instructor:** Dr. Hayaht Al-Fagham

---

## Project Overview
This project investigates English SMS spam detection with a specific focus on messages containing informal abbreviations (e.g., `u`, `ur`, `txt`, `pls`). We compare a traditional word-based NLP pipeline against a pretrained semantic sentence-embedding pipeline to answer our experimental question:

> **Experimental Question:** *Which method detects spam messages containing abbreviations more reliably?*

---

## Team Members & Responsibilities
| No. | Name | Student ID | Primary Responsibility |
| :-: | :--- | :---: | :--- |
| 1 | Amani Saeed Alghamdi | 2240000143 | Dataset preparation, preprocessing, abbreviation identification, and stratified data splitting |
| 2 | Ranya Ali Alshamrany | 2240003330 | Implementation, hyperparameter tuning, and evaluation of TF-IDF + Logistic Regression |
| 3 | Maria Mohammed Alsadiq | 2240005715 | Implementation, hyperparameter tuning, and evaluation of MPNet + Linear SVM |

---

## Dataset
- **Source:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Size:** 5,574 raw English SMS messages → **5,159 unique messages** after removing 415 duplicates (4,517 Ham, 642 Spam).
- **Abbreviation Detection:** A predefined dictionary of 39 common SMS abbreviations is used with regular expressions to flag abbreviated messages (1,347 messages) without altering the original text.
- **Data Splits (Stratified, Seed = 42):** 70% Train (3,611) / 15% Development (774) / 15% Test (774).

---

## Methods Compared
1. **Method 1 (Traditional):** `TF-IDF` (retaining single-character tokens such as `u`) + `Logistic Regression` (`ngram_range=(1, 2)`, `C=10.0`, `class_weight=None`).
2. **Method 2 (Pretrained Language Model):** Fixed pretrained `sentence-transformers/all-mpnet-base-v2` embeddings (768-dim) + `LinearSVC` (`C=1.0`, `class_weight=None`).

---

## Key Results (Held-Out Test Set)

### Overall Test Performance (774 messages)
| Method | Accuracy | Macro F1 | Spam Recall |
| :--- | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | 98.71% | 96.89% | 89.58% |
| **MPNet + Linear SVM** | **99.22%** | **98.18%** | **94.79%** |

### Abbreviation-Focused Test Performance (185 messages)
| Method | Accuracy | Macro F1 | Spam Recall |
| :--- | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | 98.92% | 98.51% | 95.56% |
| **MPNet + Linear SVM** | **99.46%** | **99.26%** | **97.78%** |

**Key Finding:** MPNet + Linear SVM outperformed TF-IDF + Logistic Regression both overall and on naturally abbreviated SMS messages. However, expanding abbreviations in the 3 misclassified abbreviated messages did not change the predictions, showing that conversational spam phrasing remains a key challenge alongside abbreviations.

---

## How to Run the Notebook
1. Open `SMS_Spam_Detection_with_Abbreviations_Group6.ipynb` in **Google Colab** (GPU runtime for faster MPNet encoding) or **Jupyter Notebook**.
2. Run all cells in order (`Runtime → Run all`).
   - The notebook automatically installs required packages (`sentence-transformers`, `scikit-learn`, `joblib`, `ipywidgets`) and downloads the UCI dataset if not present locally.
3. Use the **Try It** interactive widget in Section 6 to test any new SMS message without retraining the models.

---

## References
1. T. A. Almeida and J. M. G. Hidalgo, *"SMS Spam Collection,"* UCI Machine Learning Repository, 2011.
2. T. A. Almeida, T. P. Silva, I. Santos, and J. M. Gómez Hidalgo, *"Text normalization and semantic indexing to enhance instant messaging and SMS spam filtering,"* Knowledge-Based Systems, vol. 108, pp. 25–32, 2016.
3. N. Reimers and I. Gurevych, *"Sentence-BERT: Sentence embeddings using Siamese BERT-networks,"* EMNLP-IJCNLP, 2019.
4. Sentence Transformers, [`all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), Hugging Face.
