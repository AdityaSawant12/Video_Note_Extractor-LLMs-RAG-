from google import genai

from config.settings import GOOGLE_API_KEY
from utils.prompts import SYSTEM_PROMPT

client = genai.Client(api_key=GOOGLE_API_KEY)


def generate_notes(transcript):

    prompt = f"""
{SYSTEM_PROMPT}

Transcript:
{transcript}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return response.text