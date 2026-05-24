from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import io
import base64
import os
from features import clean_text_series, extract_numeric_features

app = Flask(__name__)

# Load model and test data at startup
model = joblib.load('models/spam_pipeline.pkl')
X_test, y_test = joblib.load('models/test_data.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    message = data.get('message', '')
    if not message.strip():
        return jsonify({'error': 'Empty message'}), 400
    
    # Predict probability
    proba = model.predict_proba([message])[0]
    pred_class = int(model.predict([message])[0])
    confidence = proba[pred_class]
    
    # Get top 5 words that indicate spam (simple approximation using TF-IDF)
    # (We extract feature names from the pipeline's TF-IDF part)
    feature_names = None
    try:
        tfidf = model.named_steps['features'].transformer_list[0][1].named_steps['tfidf']
        feature_names = tfidf.get_feature_names_out()
    except:
        feature_names = []
    
    # Interpret words
    spam_words = []
    if pred_class == 1 and confidence > 0.7 and feature_names is not None:
        # Get feature vector from the pipeline
        features_vec = model.named_steps['features'].transform([message]).toarray()[0]
        # Only consider TF-IDF part (first len(feature_names) features)
        tfidf_scores = features_vec[:len(feature_names)]
        top_idx = np.argsort(tfidf_scores)[-5:][::-1]
        spam_words = [feature_names[i] for i in top_idx if tfidf_scores[i] > 0]
    
    return jsonify({
        'prediction': 'Spam' if pred_class == 1 else 'Not Spam',
        'confidence': round(confidence * 100, 2),
        'spam_words': spam_words[:5]
    })

@app.route('/metrics')
def metrics():
    # Generate confusion matrix and report from saved test data
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Ham', 'Spam'], output_dict=True)
    
    # Plot confusion matrix as base64 image
    fig, ax = plt.subplots(figsize=(5,4))
    ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title('Confusion Matrix')
    ax.set_xticks([0,1])
    ax.set_yticks([0,1])
    ax.set_xticklabels(['Ham', 'Spam'])
    ax.set_yticklabels(['Ham', 'Spam'])
    thresh = cm.max() / 2.
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    
    return render_template('metrics.html', 
                         confusion_matrix_img=plot_url,
                         report=report)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
