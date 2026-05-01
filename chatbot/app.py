from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

load_dotenv()

app = Flask(__name__)
model = ChatMistralAI(model="mistral-small")

messages = [
    SystemMessage(content="You are a funny ai agent")
]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    prompt = data.get("message", "").strip()

    if not prompt:
        return jsonify({"error": "Empty message"}), 400

    messages.append(HumanMessage(content=prompt))
    response = model.invoke(messages)
    messages.append(response)

    return jsonify({"reply": response.content})

@app.route("/reset", methods=["POST"])
def reset():
    global messages
    messages = [SystemMessage(content="You are a funny ai agent")]
    return jsonify({"status": "reset"})

if __name__ == "__main__":
    app.run(debug=True)