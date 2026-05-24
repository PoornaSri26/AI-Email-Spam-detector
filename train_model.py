import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import joblib
import os
from features import clean_text_series, extract_numeric_features

# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/sms_spam.csv"
df = pd.read_csv(url)
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# ------------------------------------------------------------
# 2. Handcrafted numeric features (8 features)
# ------------------------------------------------------------
numeric_transformer = FunctionTransformer(extract_numeric_features)

# ------------------------------------------------------------
# 4. Build FeatureUnion pipeline
# ------------------------------------------------------------
tfidf_pipe = Pipeline([
    ('clean', FunctionTransformer(clean_text_series)),
    ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True))
])

combined_features = FeatureUnion([
    ('tfidf', tfidf_pipe),
    ('numeric', numeric_transformer)
])

# Full pipeline with classifier
pipeline = Pipeline([
    ('features', combined_features),
    ('clf', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
])

# ------------------------------------------------------------
# 5. Train / test split & hyperparameter tuning
# ------------------------------------------------------------
X = df['message']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

param_grid = {
    'clf__C': [0.1, 1.0, 10.0],
    'clf__solver': ['liblinear', 'lbfgs']
}

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print(f"Best parameters: {grid.best_params_}")
print(f"Cross-validation F1-score: {grid.best_score_:.4f}")

# ------------------------------------------------------------
# 6. Evaluate on test set
# ------------------------------------------------------------
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# ------------------------------------------------------------
# 7. Save model and test data
# ------------------------------------------------------------
os.makedirs('models', exist_ok=True)
joblib.dump(best_model, 'models/spam_pipeline.pkl')
joblib.dump((X_test, y_test), 'models/test_data.pkl')
print("Model and test data saved to 'models/'")

# ------------------------------------------------------------
# 8. Plot confusion matrix (optional)
# ------------------------------------------------------------
os.makedirs('plots', exist_ok=True)
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = [0,1]
plt.xticks(tick_marks, ['Ham', 'Spam'])
plt.yticks(tick_marks, ['Ham', 'Spam'])
thresh = cm.max() / 2.
for i in range(2):
    for j in range(2):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.savefig('plots/confusion_matrix.png')
print("Confusion matrix plot saved to 'plots/'")
