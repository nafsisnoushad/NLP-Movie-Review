import joblib
from  preprocess import clean_text

model=joblib.load('models/sentiment_model.pkl')
vectorizer=joblib.load('models/vectorizer.pkl')

def predict_review(text):
    text=clean_text(text)
    vector=vectorizer.transform([text])
    prediction=model.predict(vector)[0]
    if prediction == 1:
        return "Positive"
    else:
        return "Negative"
# print(predict_review("This movie was fantastic! I loved it."))