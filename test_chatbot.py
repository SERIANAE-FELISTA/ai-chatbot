from chatbot import predict_intent


def test_known_intents():
    assert predict_intent("hello") == "greeting"
    assert predict_intent("how much are the fees?") == "fees"
    assert predict_intent("how can I apply?") == "admission"


def test_gibberish_is_rejected():
    assert predict_intent("zzzz qqqq") is None
