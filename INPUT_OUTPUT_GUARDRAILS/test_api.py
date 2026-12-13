from dotenv import load_dotenv
import os

# Load the API key from .env
load_dotenv()

# Read the API key
api_key = os.getenv("OPENAI_API_KEY")

# Check whether the API key exists
if api_key:
    print("OpenAI API key loaded successfully!")
else:
    print("API key not found!")