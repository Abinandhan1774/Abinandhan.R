
try:
    from .offline_guardrail import check_input, check_output
    from .mock_ai import generate_mock_response
except ImportError:
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from guardrails.offline_guardrail import check_input, check_output
    from guardrails.mock_ai import generate_mock_response


def run_chatbot():

    print("==============================")
    print(" INPUT AND OUTPUT GUARDRAILS ")
    print("       OFFLINE VERSION       ")
    print("==============================")

    user_message = input("\nEnter your question: ")

    # Step 1: Check user input
    allowed, reason = check_input(user_message)

    if not allowed:
        print("\nInput Blocked:", reason)
        return

    print("\nInput Guardrail: PASSED")

    # Step 2: Generate mock AI response
    ai_response = generate_mock_response(user_message)

    # Step 3: Check AI output
    output_allowed, output_reason = check_output(ai_response)

    if not output_allowed:
        print("\nAI Response Blocked:", output_reason)
        return

    print("\nOutput Guardrail: PASSED")

    print("\nAI Answer:")
    print(ai_response)


if __name__ == "__main__":
    run_chatbot()
