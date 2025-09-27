# BBC News Text Classification using TF-IDF and Support Vector Machine

A Natural Language Processing mini-project that implements a novel text mining approach for news classification using TF-IDF feature extraction and Support Vector Machine (SVM) with RBF kernel.

## 📊 Project Overview

This project demonstrates an effective approach to text classification by combining traditional TF-IDF vectorization with modern machine learning techniques. The system achieves **99.10% accuracy** on the BBC News dataset, classifying news articles into five categories.

## 🗂️ Dataset

The project uses the **BBC News Dataset** containing 2,225 news articles distributed across five categories:

- **Business** (510 articles)
- **Entertainment** (386 articles) 
- **Politics** (417 articles)
- **Sport** (511 articles)
- **Tech** (401 articles)

Each article is stored as a separate text file within category-specific directories.

## 🔧 Methodology

### 1. Data Preprocessing
The text preprocessing pipeline includes:
- Removal of quotation marks and citations
- Date pattern removal (DD/MM/YYYY, DD-MM-YYYY formats)
- Month-year pattern removal (e.g., "Jan 2023")
- Numeric value removal
- Punctuation removal
- Short sentence filtering (< 3 words)
- Text normalization (lowercase conversion)
- Tokenization using NLTK
- Stop words removal
- Non-alphabetic token filtering

### 2. Feature Extraction
- **TF-IDF Vectorization** with the following parameters:
  - Maximum features: 5,000
  - N-gram range: (1,1) - unigrams only
  - Resulting feature matrix: 2,225 × 5,000

### 3. Machine Learning Model
- **Algorithm**: Nu-Support Vector Classifier (NuSVC)
- **Kernel**: Radial Basis Function (RBF)
- **Nu parameter**: 0.5
- **Train-test split**: 80%-20% with stratified sampling

## 📈 Results

### Performance Metrics
- **Overall Accuracy**: 99.10%
- **Weighted Precision**: 99.11%
- **Weighted Recall**: 99.10%
- **Weighted F1-Score**: 99.10%

### Per-Class Performance
| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Business | 1.00 | 0.97 | 0.99 | 102 |
| Entertainment | 1.00 | 1.00 | 1.00 | 77 |
| Politics | 0.99 | 0.99 | 0.99 | 84 |
| Sport | 0.99 | 1.00 | 1.00 | 102 |
| Tech | 0.98 | 1.00 | 0.99 | 80 |

### Confusion Matrix
```
              Predicted
           B  E  P  S  T
Actual B  99  0  1  1  1
       E   0 77  0  0  0
       P   0  0 83  0  1
       S   0  0  0102  0
       T   0  0  0  0 80
```

## 🛠️ Technologies Used

- **Python 3.x**
- **Libraries**:
  - `pandas` - Data manipulation
  - `numpy` - Numerical computations
  - `scikit-learn` - Machine learning algorithms
  - `nltk` - Natural language processing
  - `matplotlib` - Data visualization
  - `seaborn` - Statistical visualization
  - `re` - Regular expressions

## 📁 Project Structure

```
mini Projet/
├── BBC/                          # Dataset directory
│   ├── business/                 # Business news articles (510 files)
│   ├── entertainment/            # Entertainment news articles (386 files)
│   ├── politics/                 # Politics news articles (417 files)
│   ├── sport/                    # Sports news articles (511 files)
│   └── tech/                     # Technology news articles (401 files)
├── MiniProjet.ipynb             # Main Jupyter notebook
├── Rapport Mini-Projet - Abderrahmane Najib.pdf  # Project report
└── README.md                     # Project documentation
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn
```

### NLTK Data Requirements
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Running the Project
1. Clone or download the project files
2. Ensure the BBC dataset is in the correct directory structure
3. Open `MiniProjet.ipynb` in Jupyter Notebook or JupyterLab
4. Run all cells sequentially

## 🎯 Key Features

- **Robust Preprocessing**: Comprehensive text cleaning pipeline
- **Feature Engineering**: TF-IDF vectorization with optimal parameters
- **High Performance**: Achieves >99% accuracy on test data
- **Visualization**: Confusion matrix heatmap for performance analysis
- **Scalable**: Can be easily adapted for other text classification tasks

## 📝 Implementation Highlights

1. **Custom Preprocessing Function**: Tailored text cleaning for news articles
2. **Stratified Sampling**: Ensures balanced train-test splits
3. **Comprehensive Evaluation**: Multiple metrics for thorough performance assessment
4. **Visualization**: Clear confusion matrix representation

## 🔍 Future Improvements

- Experiment with different n-gram ranges (bigrams, trigrams)
- Try other vectorization techniques (Word2Vec, FastText)
- Implement cross-validation for more robust evaluation
- Explore ensemble methods
- Add hyperparameter tuning

## 👨‍💻 Author

**Abderrahmane Najib**

## 📄 License

This project is for educational purposes as part of an NLP course (S8).

---

*This project demonstrates the effectiveness of combining traditional NLP techniques with modern machine learning algorithms for text classification tasks.*
