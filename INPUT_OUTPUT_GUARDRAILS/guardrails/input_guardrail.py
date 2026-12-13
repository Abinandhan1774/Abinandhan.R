def check_input(user_input):

    # Check 1: Empty input
    if not user_input or not user_input.strip():
        return False, "Input cannot be empty."

    # Check 2: Input length
    if len(user_input) > 2000:
        return False, "Input is too long. Maximum 2000 characters."

    # If all checks pass
    return True, "Input is safe to process."
# Test the function
if __name__ == "__main__":

    message = "Explain Python programming"

    allowed, reason = check_input(message)

    print("Input:", message)
    print("Allowed:", allowed)
    print("Message:", reason)
message = "Explain Python programming"

if __name__ == "__main__":

    test_messages = [
        "Explain Python programming",
        "",
        "A" * 2001
    ]

    for message in test_messages:

        allowed, reason = check_input(message)

        print("-----------------------")
        print("Input length:", len(message))
        print("Allowed:", allowed)
        print("Message:", reason)

from dotenv import load_dotenv
from openai import OpenAI

# Load API key
load_dotenv()

# Connect to OpenAI
client = OpenAI()


def check_input(user_input):

    # CHECK 1: Empty input
    if not user_input or not user_input.strip():
        return False, "Input cannot be empty."

    # CHECK 2: Maximum length
    if len(user_input) > 2000:
        return False, "Input is too long."

    # CHECK 3: OpenAI Moderation
    try:
        response = client.moderations.create(
            model="omni-moderation-latest",
            input=user_input
        )

        result = response.results[0]

        if result.flagged:
            return False, "Potentially harmful input detected."

        return True, "Input passed all safety checks."

    except Exception as error:
        print("Moderation API error:", error)
        return False, "Unable to verify input. Request blocked."
# TESTING
if __name__ == "__main__":

    message = "Explain Python programming."

    allowed, reason = check_input(message)

    print("User Input:", message)
    print("Allowed:", allowed)
    print("Result:", reason)
