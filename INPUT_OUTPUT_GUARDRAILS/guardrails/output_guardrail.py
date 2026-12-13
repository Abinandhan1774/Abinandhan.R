
from dotenv import load_dotenv
from openai import OpenAI

# Load API key
load_dotenv()

# Connect to OpenAI
client = OpenAI()


def check_output(ai_response):

    # CHECK 1: Empty response
    if not ai_response or not ai_response.strip():
        return False, "AI response is empty."

    # CHECK 2: Maximum response length
    if len(ai_response) > 5000:
        return False, "AI response is too long."

    # CHECK 3: OpenAI Moderation
    try:
        response = client.moderations.create(
            model="omni-moderation-latest",
            input=ai_response
        )

        result = response.results[0]

        if result.flagged:
            return False, "Unsafe AI response detected."

        return True, "AI response passed safety checks."

    except Exception as error:
        print("Moderation API error:", error)

        # Block if moderation cannot be completed
        return False, "Unable to verify AI response."


# TESTING
if __name__ == "__main__":

    generated_text = "Python is a programming language."

    allowed, reason = check_output(generated_text)

    print("AI Response:", generated_text)
    print("Allowed:", allowed)
    print("Result:", reason)
