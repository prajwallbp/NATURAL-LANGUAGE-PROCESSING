import streamlit as st
import pandas as pd
import requests
import io
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# 1. Page Configuration
st.set_page_config(page_title="AI Spam Detector", page_icon="🛡️", layout="centered")

st.title("🛡️ AI Spam & Scam Detector")
st.write("Enter any email or SMS message below to check if it's safe or spam.")

# 2. Load Dataset & Train Model (Cached so it only runs once)
@st.cache_resource
def load_and_train_model():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    response = requests.get(url)
    df = pd.read_csv(io.StringIO(response.text), sep='\t', header=None, names=['label', 'text'])
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(df['text'])
    y = df['label_num']
    
    model = MultinomialNB()
    model.fit(X, y)
    
    return vectorizer, model

with st.spinner("Loading machine learning model..."):
    vectorizer, model = load_and_train_model()

st.success("Model loaded successfully!")

# 3. User Input Section
user_message = st.text_area("Message Content:", placeholder="e.g., URGENT! You have won a $1,000 gift card...", height=150)

if st.button("Analyze Message", type="primary"):
    if user_message.strip() == "":
        st.warning("Please enter a message to test.")
    else:
        # Predict
        vectorized_text = vectorizer.transform([user_message])
        prediction = model.predict(vectorized_text)[0]
        probabilities = model.predict_proba(vectorized_text)[0]
        
        st.divider()
        
        # Display Result
        if prediction == 1:
            st.error("🚨 **Result: SPAM DETECTED**")
            st.metric(label="Confidence Level", value=f"{probabilities[1]*100:.1f}%")
        else:
            st.success("🟢 **Result: SAFE (HAM)**")
            st.metric(label="Confidence Level", value=f"{probabilities[0]*100:.1f}%")