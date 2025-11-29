# REVISED nlp_model.py

import pandas as pd
import numpy as np
import re
import joblib
import nltk # <--- ADDED NLTK IMPORT

# NLTK Libraries for Text Processing
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --- 1. CONFIGURATION AND INITIALIZATION ---
DATA_PATH = 'IMDB Dataset.csv' # ASSUMING THIS IS YOUR FILE NAME
MODEL_FILE = 'sentiment_model.pkl'
VECTORIZER_FILE = 'tfidf_vectorizer.pkl'

# Download NLTK resources once (ensure this runs successfully)
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    print("NLTK download failed. Ensure you have internet access or run 'nltk.download(\"stopwords\")' manually.")

# Initialize Lemmatizer and Stop Words (Initialized INSIDE the script scope)
lemmatizer = WordNetLemmatizer()
STOPWORDS = set(stopwords.words('english'))

# --- 2. TEXT PROCESSING (A1.3) ---

def clean_and_preprocess(text):
    """
    Applies lowercasing, removes HTML tags, removes punctuation,
    removes stopwords, and performs lemmatization.
    """
    # ... (Rest of your clean_and_preprocess function remains the same)
    # 1. Lowercasing
    text = text.lower()
    
    # 2. Remove HTML Tags (The IMDB dataset often contains <br /> tags)
    text = re.sub(r'<.*?>', '', text)
    
    # 3. Remove URLs and Punctuation (Keep only letters)
    text = re.sub(r'http\S+|www\S+|\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 4. Tokenization and Removing Stop words
    tokens = text.split()
    # The fix ensures STOPWORDS is defined here:
    tokens = [word for word in tokens if word not in STOPWORDS] 
    
    # 5. Lemmatization (A1.3)
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return " ".join(tokens)

# --- 3. TRAINING PIPELINE ---

def train_and_save_model():
    print("--- Starting Sentiment Analysis Model Training ---")

    # Load Data and map target to Binary Class (A1.6: The Pipeline)
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"ERROR: Dataset not found at {DATA_PATH}. Please download '{DATA_PATH}' and place it in the script directory.")
        return

    # Map target variable 'sentiment' to binary 0/1 (Binary Classification)
    df['sentiment'] = df['sentiment'].map({'negative': 0, 'positive': 1})
    
    X = df['review']
    y = df['sentiment']

    # Apply Text Processing to all reviews
    print("Applying text cleaning and preprocessing...")
    # This call now works because STOPWORDS and lemmatizer are defined globally in the script scope.
    X_cleaned = X.apply(clean_and_preprocess)
    
    # ... (Rest of the training code is fine)
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_cleaned, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature Engineering (A1.5: Tf-Idf And Custom Features/N-grams)
    print("Fitting Tf-Idf Vectorizer...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Modelling (A1.6: Text Classification)
    print("Training Logistic Regression Model...")
    model = LogisticRegression(solver='liblinear', random_state=42, C=1.0)
    model.fit(X_train_vec, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:\n", report)
    
    # Save the fitted vectorizer and the model
    print("\nSaving model assets...")
    joblib.dump(vectorizer, VECTORIZER_FILE)
    joblib.dump(model, MODEL_FILE)
    print(f"Assets saved: {VECTORIZER_FILE} and {MODEL_FILE}")


if __name__ == '__main__':
    train_and_save_model()