from flask import Flask, render_template, request, jsonify
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

with open("docs.json") as f:
    documents = json.load(f)

doc_texts = [doc["content"] for doc in documents]

vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(doc_texts)


@app.route("/")
def home():
    return render_template("index.html")

def retrieve_context(query):

    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(query_vector, doc_vectors)

    top_index = similarities.argmax()

    if similarities[0][top_index] < 0.1:
        return "Sorry, I could not find the answer in the knowledge base."

    return documents[top_index]["content"]


@app.route("/chat", methods=["POST"])
def chat():

    user_message = request.json["message"]

    answer = retrieve_context(user_message)

    return jsonify({"response": answer})


if __name__ == "__main__":
    app.run(debug=True)