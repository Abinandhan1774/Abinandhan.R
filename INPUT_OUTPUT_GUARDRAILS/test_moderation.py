
from dotenv import load_dotenv
from openai import OpenAI

# Load API key from .env
load_dotenv()

# Connect to OpenAI
client = OpenAI()

# Sample user message
user_message = "Explain Python programming in simple words."

# Send message to Moderation API
response = client.moderations.create(
    model="omni-moderation-latest",
    input=user_message
)

# Get moderation result
result = response.results[0]

# Check whether the message is flagged
if result.flagged:
    print("Input BLOCKED")
    print("Reason: Potentially unsafe content detected.")
else:
    print("Input ALLOWED")
    print("Message passed moderation.")
