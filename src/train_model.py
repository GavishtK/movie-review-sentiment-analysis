import random
import pandas as pd

from nltk.corpus import movie_reviews

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from dataset import clean_text


# Load dataset
documents = []

for category in movie_reviews.categories():
    for fileid in movie_reviews.fileids(category):
        documents.append((
            movie_reviews.raw(fileid),
            category
        ))

random.shuffle(documents)                                                           #shuffle data

df = pd.DataFrame(documents, columns=["review", "sentiment"])                        #create datafraame
df["clean_review"] = df["review"].apply(clean_text)                                  #clean texr
vectorizer = TfidfVectorizer(max_features=5000)                                      # tf-idf 
X = vectorizer.fit_transform(df["clean_review"])
y = df["sentiment"]
X_train, X_test, y_train, y_test = train_test_split(                                 #train test split
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression(max_iter=1000)                                               #train model
model.fit(X_train, y_train)
y_pred = model.predict(X_test)                                                          #predicrt
print("Accuracy:", accuracy_score(y_test, y_pred))                                      #evaluate
print("\nClassification Report:\n", classification_report(y_test, y_pred))
