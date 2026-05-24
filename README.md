# AI Spam Detector

A high-accuracy spam detection web application using advanced NLP techniques and feature engineering. Achieves **98.74% accuracy** on the SMS Spam Collection dataset.

## Features

- **Advanced ML Pipeline**: Feature union combining TF-IDF with 8 handcrafted numeric features
- **High Accuracy**: 98.74% test accuracy with Logistic Regression and hyperparameter tuning
- **Real-time Detection**: AJAX-powered predictions with confidence scores
- **Model Interpretation**: Displays top spam indicator words
- **Performance Metrics**: Confusion matrix and classification report visualization
- **Modern UI**: Responsive Bootstrap 5 interface with gradient styling
- **Example Messages**: Built-in ham/spam examples for testing

## Project Structure

```
spam-detector/
├── app.py                 # Flask web application
├── train_model.py         # Training pipeline and feature engineering
├── features.py            # Shared feature extraction functions
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── templates/
│   ├── index.html         # Main UI with prediction form
│   └── metrics.html       # Confusion matrix & classification report
├── static/
│   ├── style.css          # Custom styles (gradients, cards, animations)
│   └── script.js          # AJAX & dynamic confidence bar
├── models/                # (auto-created)
│   ├── spam_pipeline.pkl  # Full feature + classifier pipeline
│   └── test_data.pkl      # Saved test set for metrics page
└── plots/                 # (auto-created)
    └── confusion_matrix.png
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this project

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download NLTK data:
```bash
python -c "import nltk; nltk.download('punkt')"
```

## Training the Model

Train the spam detection model on the SMS Spam Collection dataset:

```bash
python train_model.py
```

**Expected Output:**
```
Best parameters: {'clf__C': 10.0, 'clf__solver': 'liblinear'}
Cross-validation F1-score: 0.9535

Test Accuracy: 0.9874 (98.74%)

Classification Report:
              precision    recall  f1-score   support

         Ham       0.99      0.99      0.99       966
        Spam       0.96      0.95      0.95       149

    accuracy                           0.99      1115
```

This will:
- Download the SMS Spam Collection dataset
- Train the model with feature engineering
- Save the trained pipeline to `models/spam_pipeline.pkl`
- Save test data to `models/test_data.pkl`
- Generate a confusion matrix plot in `plots/confusion_matrix.png`

## Running the Application

Start the Flask web server:

```bash
python app.py
```

The application will be available at: **http://127.0.0.1:5000**

## Usage

### Detecting Spam

1. Open the application in your browser
2. Paste your message/email in the text area
3. Click "🔍 Detect Spam"
4. View the prediction with confidence score and spam indicators

### Example Messages

Use the built-in example buttons to test:
- **📌 Example: Ham** - Legitimate message
- **⚠️ Example: Spam** - Typical spam message

### View Model Metrics

Click "📊 View Model Metrics" to see:
- Confusion matrix visualization
- Precision, recall, F1-score for each class
- Overall accuracy

## Technical Details

### Feature Engineering

The model uses a **FeatureUnion** combining:

1. **TF-IDF Features** (n-grams 1-2, max 5000 features)
   - Text preprocessing: lowercase, punctuation removal, stemming
   - Captures word patterns and importance

2. **Handcrafted Numeric Features** (8 features)
   - Message length
   - Uppercase character ratio
   - Exclamation mark count
   - Digit count
   - Word count
   - Average word length
   - Special character count
   - Uppercase character count

### Model

- **Algorithm**: Logistic Regression with balanced class weights
- **Hyperparameters**: Tuned via GridSearchCV (C=10.0, solver=liblinear)
- **Cross-validation**: 5-fold CV with F1-score optimization

### Why This Works

Spam messages often have distinct characteristics:
- All-caps text ("FREE!!!")
- Many exclamation marks
- Numbers and special characters
- Specific word patterns

The combination of TF-IDF and numeric features captures both semantic patterns and structural characteristics of spam.

## Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 98.74% |
| Ham Precision | 0.99 |
| Ham Recall | 0.99 |
| Spam Precision | 0.96 |
| Spam Recall | 0.95 |
| Spam F1-Score | 0.95 |

## Dependencies

- Flask 3.0.0
- scikit-learn >= 1.5.0
- pandas >= 2.2.0
- numpy >= 1.26.0
- matplotlib >= 3.8.0
- joblib >= 1.3.0
- requests >= 2.31.0
- nltk >= 3.8.0

## Troubleshooting

### Model Loading Error

If you see `AttributeError: Can't get attribute 'clean_text_series'`, ensure:
- `features.py` exists in the project root
- Both `train_model.py` and `app.py` import from `features.py`
- Retrain the model after any changes to feature functions

### Prediction Error

If you see `AttributeError: 'list' object has no attribute 'apply'`, ensure:
- The `clean_text_series` function in `features.py` handles both pandas Series and lists
- Retrain the model after fixing the function

## Future Enhancements

- User feedback loop for continuous learning
- File upload support (.eml, .txt files)
- LIME/SHAP for model interpretation
- Multi-language support
- API endpoint for programmatic access
- Docker containerization
- Production deployment with Gunicorn/Nginx

## License

This project is for educational purposes. The SMS Spam Collection dataset is publicly available for research.

## Acknowledgments

- SMS Spam Collection Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)
- scikit-learn documentation
- Flask web framework
