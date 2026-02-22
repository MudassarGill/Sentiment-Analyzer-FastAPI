import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Load dataset and return X, y
def load_and_preprocess_data(csv_path: str):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()  # remove spaces in column names

    # Drop rows where clean_text or category is missing
    df = df.dropna(subset=['clean_text', 'category'])
    df['clean_text'] = df['clean_text'].astype(str)

    X = df['clean_text']
    y = df['category']
    return X, y

# Train-test split
def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

# TF-IDF vectorizer
def get_tfidf_vectorizer(X_train, max_features=5000):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    return vectorizer, X_train_tfidf

def transform_text(vectorizer, X):
    return vectorizer.transform(X)