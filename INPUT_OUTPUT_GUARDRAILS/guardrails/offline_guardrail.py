
def check_input(user_input):

    if not user_input or not user_input.strip():
        return False, "Input cannot be empty."

    if len(user_input) > 2000:
        return False, "Input is too long."

    return True, "Input passed local checks."


def check_output(ai_response):

    if not ai_response or not ai_response.strip():
        return False, "AI response is empty."

    if len(ai_response) > 5000:
        return False, "AI response is too long."

    return True, "Output passed local checks."
