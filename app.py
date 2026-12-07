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