import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os
from preprocess import clean_text

# Load dataset
data=pd.read_csv("data/IMDB Dataset.csv")
# Clean text data
data['review']=data['review'].apply(clean_text)
#convert labels
data['sentiment']=data['sentiment'].map({'positive':1, 'negative':0})
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data['review'], data['sentiment'], test_size=0.2, random_state=42)
#TF-IDF Vectorization
vectorizer=TfidfVectorizer(max_features=5000)
X_train=vectorizer.fit_transform(X_train)
X_test=vectorizer.transform(X_test)
#model 
model=LogisticRegression()
model.fit(X_train, y_train)
# evaluation
pred=model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
os.makedirs("models", exist_ok=True)
#save the model 
joblib.dump(model, 'models/sentiment_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')