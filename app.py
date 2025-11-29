# app.py

import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
# Note: You need to ensure NLTK resources ('stopwords', 'wordnet') are downloaded locally.

# --- 1. CONFIGURATION AND ASSET LOADING ---
MODEL_FILE = 'sentiment_model.pkl'
VECTORIZER_FILE = 'tfidf_vectorizer.pkl'

# Load the trained model and vectorizer
try:
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
except FileNotFoundError:
    st.error("Model assets not found! Please run 'nlp_model.py' first to train and save the model.")
    st.stop()

# Initialize NLTK components for preprocessing new input
lemmatizer = WordNetLemmatizer()
STOPWORDS = set(stopwords.words('english'))

# --- 2. PREPROCESSING FUNCTION (Must match the training function) ---

def clean_and_preprocess_single(text):
    """Preprocessing pipeline for a single input text."""
    # 1. Lowercasing
    text = text.lower()
    # 2. Remove HTML Tags
    text = re.sub(r'<.*?>', '', text)
    # 3. Remove URLs and Punctuation (Keep only letters)
    text = re.sub(r'http\S+|www\S+|\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    # 4. Tokenization and Removing Stop words
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]
    # 5. Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

# --- 3. STREAMLIT APP LAYOUT ---

st.set_page_config(page_title="Movie Review Sentiment Analyzer", layout="centered")

st.title("🎬 Movie Review Sentiment Analyzer")
st.markdown("### Binary Classification (Positive/Negative) using NLP")

# Text input for the review
user_input = st.text_area(
    "Enter a movie review to predict its sentiment:",
    height=200,
    placeholder="e.g., This movie was an absolute masterpiece! The acting and plot were phenomenal."
)

if st.button("Analyze Sentiment"):
    if user_input:
        with st.spinner('Analyzing...'):
            # Preprocess the input text
            cleaned_input = clean_and_preprocess_single(user_input)
            
            # Feature Extraction (uses saved TfidfVectorizer)
            input_vector = vectorizer.transform([cleaned_input])
            
            # Prediction (uses saved Logistic Regression Model)
            prediction = model.predict(input_vector)[0]
            probability = model.predict_proba(input_vector)[0]
            
            # Display results
            st.markdown("---")
            if prediction == 1:
                st.success(f"✅ Predicted Sentiment: **POSITIVE**")
                st.balloons()
            else:
                st.error(f"❌ Predicted Sentiment: **NEGATIVE**")
                
            st.write(f"Confidence (Positive): **{probability[1]*100:.2f}%**")
            st.write(f"Confidence (Negative): **{probability[0]*100:.2f}%**")

    else:
        st.warning("Please enter a movie review to analyze.")

st.markdown("---")
st.caption("Model trained using Logistic Regression on the 50k IMDB Dataset with Tf-Idf and N-gram features.")