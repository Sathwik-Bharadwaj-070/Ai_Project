from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample Dataset (small and built-in)
messages = [
    "You have won 1 crore lottery!", 
    "Congratulations! You won free recharge.", 
    "Call this number to claim prize.",
    "Hurry! Get free gift voucher now.",
    "Let's meet for lunch tomorrow.",
    "Are you coming to class today?",
    "Don't forget to bring your notebook.",
    "Can you send me the notes?"
]

labels = [1, 1, 1, 1, 0, 0, 0, 0]   # 1 = Spam, 0 = Not Spam

# Convert text → numbers (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(messages)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X, labels)

print("📩 Simple AI Spam Message Detector")
print("----------------------------------")

while True:
    msg = input("\nEnter a message (or type 'exit'): ")

    if msg.lower() == "exit":
        print("Bye")
        break

    data = vectorizer.transform([msg])
    prediction = model.predict(data)[0]

    if prediction == 1:
        print("⚠️ Result: SPAM message")
    else:
        print("✅ Result: NOT SPAM message")
