import os
import json
from flask import Flask, render_template, request
from markupsafe import Markup
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Read the Groq API key from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("Environment variable GROQ_API_KEY is not set. Please set it.")

# Initialize Groq-backed LLM
groq_model = ChatGroq(
    model="llama-3.3-70b-versatile",  # or whichever model is appropriate
    groq_api_key=GROQ_API_KEY
)

# Set up conversation memory and chain
memory = ConversationBufferWindowMemory(k=3)
conversation = ConversationChain(llm=groq_model, memory=memory)

@app.route('/')
def home():
    # Renders a page with a form to input a “topic”
    return render_template('index.html')

@app.route('/generate', methods=['GET', 'POST'])
def generate():
    if request.method == 'POST':
        topic = request.form.get('topic', '').strip()
        if not topic:
            return render_template("generate.html", assignment="No topic provided.")
        
        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Generate a short 3-question assignment on the topic: {topic}"
        )
        raw_assignment = conversation.run(prompt.format(topic=topic))
        # Replace newline characters with HTML <br> tags
        assignment = Markup(raw_assignment.replace('\n', '<br>'))
        return render_template("generate.html", assignment=assignment)
    else:
        return render_template("generate.html", assignment=None)

@app.route('/evaluate', methods=['GET', 'POST'])
def evaluate():
    result = None
    if request.method == 'POST':
        answer = request.form.get('answer', '').strip()
        if not answer:
            result = {
                "feedback": "No answer submitted.",
                "score": "N/A",
                "ai_generated": "N/A"
            }
        else:
            eval_prompt = PromptTemplate(
                input_variables=["answer"],
                template="""
                You are an expert teacher and strict AI detector.
                Evaluate this student's answer: "{answer}".
                1. Provide constructive feedback.
                2. Give a score out of 5.
                3. Predict whether this answer is AI-generated (Yes or No).
                Be very strict while verifying if the answer is AI-generated.
                Return output in JSON format like:
                {{
                    "feedback": "...",
                    "score": 4,
                    "ai_generated": "Yes/No"
                }}
                """
            )
            response = conversation.run(eval_prompt.format(answer=answer))
            try:
                result = json.loads(response)
            except json.JSONDecodeError:
                # If JSON parsing fails, return raw response as feedback
                result = {
                    "feedback": response,
                    "score": "N/A",
                    "ai_generated": "N/A"
                }

    return render_template("evaluate.html", result=result)


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)


# load_dotenv
