from pydantic import BaseModel

from packages.core.llm import ChatMessage, MockLLMProvider, generate_structured


class LeavePolicy(BaseModel):
    days: int
    leave_type: str


def test_structured_output_recovers_from_invalid_json() -> None:
    mock = MockLLMProvider(
        scripted_responses=[
            "Sorry, here is the answer: 24 days",  # invalid JSON on attempt 1
            '{"days": 24, "leave_type": "Earned Leave"}',  # valid JSON on attempt 2
        ]
    )
    parsed, resp = generate_structured(
        mock,
        messages=[ChatMessage(role="user", content="How many earned leave days?")],
        response_model=LeavePolicy,
        max_retries=2,
    )
    assert parsed.days == 24
    assert parsed.leave_type == "Earned Leave"
    assert resp.attempts == 2
    assert resp.cost_usd > 0
