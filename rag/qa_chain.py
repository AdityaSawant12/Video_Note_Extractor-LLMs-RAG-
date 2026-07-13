import time
from google import genai
from config.settings import GOOGLE_API_KEY

client = genai.Client(api_key=GOOGLE_API_KEY)

SYSTEM_PROMPT = """
You are an intelligent AI assistant.

Answer ONLY from the provided context.

If the answer is not present in the context,
reply exactly:

I couldn't find this information in the video.

Do not make up information.
"""


def generate_answer(question, documents):

    context = "\n\n".join(
        [doc.page_content for doc in documents]
    )

    prompt = f"""
{SYSTEM_PROMPT}

Context:
{context}

Question:
{question}

Answer:
"""

    retries = 3

    for attempt in range(retries):

        try:

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )

            return response.text

        except Exception as e:

            print(f"\nRetry {attempt+1}/{retries}...")

            print(e)

            time.sleep(2)

    return "❌ Failed to generate answer after multiple retries."