from app.providers.ollama import OllamaProvider
from app.schemas import ChatCompletionRequest


def test_to_ollama_payload_maps_max_tokens():
    request = ChatCompletionRequest(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=50,
    )

    payload = OllamaProvider._to_ollama_payload(request)

    assert payload["model"] == "llama3.2:3b"
    assert payload["options"] == {"num_predict": 50}
    assert payload["stream"] is False


def test_to_ollama_payload_skips_missing_options():
    request = ChatCompletionRequest(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": "hi"}],
    )

    payload = OllamaProvider._to_ollama_payload(request)

    assert payload["options"] == {}


def test_from_ollama_response_builds_openai_format():
    data = {
        "message": {"role": "assistant", "content": "Hello!"},
        "prompt_eval_count": 10,
        "eval_count": 3,
        "done_reason": "stop",
    }

    response = OllamaProvider._from_ollama_response(data, "llama3.2:3b")

    assert response.choices[0].message.content == "Hello!"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.total_tokens == 13
    assert response.id.startswith("chatcmpl-")