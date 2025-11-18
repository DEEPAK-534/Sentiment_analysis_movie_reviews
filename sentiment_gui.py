import tkinter as tk
from tkinter import messagebox
import pickle as pk
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already
nltk.download('stopwords')

# Load model and vectorizer
model = pk.load(open('model.pkl', 'rb'))
cv = pk.load(open('scaler.pkl', 'rb'))

# Clean input review
def clean_single_review(review):
    return ' '.join(word for word in review.split() if word.lower() not in stopwords.words('english'))

# Predict sentiment function
def predict_sentiment():
    user_input = entry.get("1.0", tk.END).strip()
    if not user_input:
        messagebox.showwarning("Input Error", "Please enter a movie review.")
        return
    
    cleaned = clean_single_review(user_input)
    vectorized = cv.transform([cleaned]).toarray()
    prediction = model.predict(vectorized)[0]
    
    result = "Positive 😊" if prediction == 1 else "Negative 😞"
    result_label.config(text=f"Sentiment: {result}")

# GUI setup
root = tk.Tk()
root.title("Movie Sentiment Analysis")
root.geometry("500x400")

title = tk.Label(root, text="Enter Movie Review", font=("Helvetica", 16))
title.pack(pady=10)

entry = tk.Text(root, height=8, width=60, font=("Arial", 12))
entry.pack(pady=10)

predict_button = tk.Button(root, text="Analyze Sentiment", command=predict_sentiment,
                           font=("Helvetica", 12), bg="blue", fg="white")
predict_button.pack(pady=10)

result_label = tk.Label(root, text="", font=("Helvetica", 16), fg="green")
result_label.pack(pady=20)

root.mainloop()
