import os
import sys
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Add model directory to path so preprocessing can be imported from anywhere
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_preprocess_data, split_data, get_tfidf_vectorizer, transform_text


# Resolve paths relative to the project root (one level up from model/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "Data")

# Ensure save folder exists
os.makedirs(DATA_DIR, exist_ok=True)

# 1️⃣ Load pre-cleaned CSV
csv_path = os.path.join(DATA_DIR, "Twitter_Data.csv")
X, y = load_and_preprocess_data(csv_path)

# 2️⃣ Train-test split
X_train, X_test, y_train, y_test = split_data(X, y)

# 3️⃣ TF-IDF vectorization
vectorizer, X_train_tfidf = get_tfidf_vectorizer(X_train)
X_test_tfidf = transform_text(vectorizer, X_test)

# 4️⃣ Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_tfidf, y_train)

# 5️⃣ Evaluate
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 6️⃣ Save model and vectorizer
model_path = os.path.join(DATA_DIR, "sentiment_model.pkl")
vectorizer_path = os.path.join(DATA_DIR, "vectorizer.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

with open(vectorizer_path, "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Training done! Model and vectorizer saved.")