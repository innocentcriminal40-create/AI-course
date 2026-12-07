import json
import os
import re
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
st.title("🧠 AI Quiz Generator")
st.caption("Powered by Groq Free-Tier Models")

# --- Sidebar Settings ---
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at https://console.groq.com/keys",
    )
    model = st.selectbox(
        "Model (Free Tier)",
        options=[
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
        ],
        index=0,
    )
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    num_questions = st.slider("Number of Questions", min_value=3, max_value=10, value=5)

# --- Session State ---
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "submitted" not in st.session_state:
    st.session_state.submitted = False


def parse_quiz_json(raw_text: str) -> list[dict]:
    """Extract and parse the JSON quiz array from the model response."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.MULTILINE)

    # Isolate the outermost JSON object in case any extra text surrounds it
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)

    data = json.loads(cleaned, strict=False)
    if isinstance(data, dict) and "questions" in data:
        return data["questions"]
    if isinstance(data, list):
        return data
    raise ValueError("Unexpected JSON format returned by model.")


def generate_quiz(key: str, selected_model: str, topic_text: str, level: str, count: int) -> list[dict]:
    client = Groq(api_key=key)
    prompt = f"""Generate a {level} difficulty multiple-choice quiz about "{topic_text}" with exactly {count} questions.

Return ONLY valid JSON matching this exact structure:
{{
  "questions": [
    {{
      "question": "Question text here?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "Option A",
      "explanation": "Brief explanation of why this answer is correct."
    }}
  ]
}}

Rules:
- Each question must have exactly 4 distinct options.
- "answer" must match one of the strings in "options" verbatim.
- Do not include unescaped newlines or double quotes inside string values.
"""

    response = client.chat.completions.create(
        model=selected_model,
        messages=[
            {"role": "system", "content": "You are a helpful quiz generator that outputs strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=4096,
        temperature=0.7,
    )

    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise ValueError("Response was truncated. Try reducing the number of questions.")

    content = choice.message.content or ""
    return parse_quiz_json(content)


# --- Quiz Generation Form ---
topic = st.text_input("Enter a quiz topic", placeholder="e.g., Python Basics, Solar System, World History")

if st.button("Generate Quiz", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar (or set GROQ_API_KEY).")
    elif not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Generating quiz..."):
            try:
                st.session_state.quiz = generate_quiz(api_key, model, topic.strip(), difficulty, num_questions)
                st.session_state.submitted = False
            except Exception as exc:
                st.error(f"Failed to generate quiz: {exc}")

# --- Display Quiz ---
if st.session_state.quiz:
    st.divider()
    with st.form("quiz_form"):
        user_answers = {}
        for idx, q in enumerate(st.session_state.quiz):
            st.subheader(f"Q{idx + 1}. {q['question']}")
            user_answers[idx] = st.radio(
                "Choose an answer:",
                options=q["options"],
                key=f"q_{idx}",
                index=None,
                label_visibility="collapsed",
            )
            st.write("")

        submitted = st.form_submit_button("Submit Answers", type="primary", use_container_width=True)
        if submitted:
            st.session_state.submitted = True

    if st.session_state.submitted:
        score = 0
        total = len(st.session_state.quiz)

        st.divider()
        st.subheader("Results")

        for idx, q in enumerate(st.session_state.quiz):
            selected = st.session_state.get(f"q_{idx}")
            correct = q["answer"]
            if selected == correct:
                score += 1
                st.success(f"**Q{idx + 1}: Correct!** ({correct})")
            else:
                st.error(f"**Q{idx + 1}: Incorrect.** You chose: `{selected or 'None'}` | Correct answer: **{correct}**")
            if q.get("explanation"):
                st.caption(f"💡 {q['explanation']}")

        st.metric("Final Score", f"{score} / {total}")