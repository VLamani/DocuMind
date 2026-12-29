import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.environ["GEMINI_MODEL"]


def generate(system, user):
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=2000,
            ),
        )
    except errors.APIError as error:
        if error.code == 429:
            raise RuntimeError("Rate limit reached. Wait and try again.")
        raise RuntimeError(f"API error {error.code}: {error.message}")

    usage = response.usage_metadata
    tokens = {"input": usage.prompt_token_count,
              "output": usage.candidates_token_count}
    return response.text or "No answer returned.", tokens