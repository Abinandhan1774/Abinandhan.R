
from openai import OpenAI
from dotenv import load_dotenv

from guardrails.input_guardrail import check_input
from guardrails.output_guardrail import check_output

# Load API key
load_dotenv()

# Connect to OpenAI
client = OpenAI()


def run_chatbot():

    print("================================")
    print(" INPUT AND OUTPUT GUARDRAILS AI ")
    print("================================")

    user_message = input("\nEnter your question: ")

    # STEP 1: Input Guardrail
    allowed, reason = check_input(user_message)

    if not allowed:
        print("\nInput Blocked:", reason)
        return

    print("\nInput Guardrail: PASSED")

    # STEP 2: Generate AI response
    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful educational assistant. Give clear and safe answers."
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ]
        )

        ai_response = response.choices[0].message.content or ""

    except Exception as error:
        print("\nAI generation failed:", error)
        return

    # STEP 3: Output Guardrail
    output_allowed, output_reason = check_output(ai_response)

    if not output_allowed:
        print("\nAI Response Blocked:", output_reason)
        return

    print("\nOutput Guardrail: PASSED")

    # STEP 4: Display safe answer
    print("\nAI Answer:")
    print(ai_response)


if __name__ == "__main__":
    run_chatbot()
