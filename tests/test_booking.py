from datetime import date, timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.services.booking_service import (
    BookingDetails,
    ask_for_missing,
    clean_field,
    process_booking_message,
)
from tests.conftest import make_fake_llm, mocked_create

TODAY = date.today()
TOMORROW = (TODAY + timedelta(days=1)).isoformat()


def test_clean_field_accepts_valid_values() -> None:
    assert clean_field("email", "ravi@example.com", TODAY) == ("ravi@example.com", None)
    assert clean_field("time", "9:30", TODAY) == ("09:30", None)
    assert clean_field("time", "half past nine", TODAY)[0] is None
    assert clean_field("date", TOMORROW, TODAY) == (TOMORROW, None)


def test_clean_field_rejects_bad_email_and_past_date() -> None:
    value, error = clean_field("email", "not-an-email", TODAY)
    assert value is None and error is not None

    yesterday = (TODAY - timedelta(days=1)).isoformat()
    value, error = clean_field("date", yesterday, TODAY)
    assert value is None and error is not None and "past" in error


def test_booking_details_rejects_past_datetime() -> None:
    with pytest.raises(ValidationError):
        BookingDetails(name="Ravi", email="ravi@example.com", date="2020-01-01", time="10:00")


def test_ask_for_missing_lists_fields() -> None:
    assert ask_for_missing(["email", "time"]) == (
        "To book your interview I still need your email address and time."
    )


def test_booking_collected_over_two_messages(db_session: Session) -> None:
    llm = make_fake_llm(
        [
            '{"wants_booking": true, "name": "Ravi Kumar", "email": null, "date": null}',
            f'{{"wants_booking": true, "email": "ravi@example.com", "date": "{TOMORROW}", '
            '"time": "10:30"}',
        ]
    )

    turn, state = process_booking_message(
        llm, db_session, "s1", "Book an interview for Ravi Kumar", [], None
    )
    assert turn is not None and turn.booking is None
    assert "email address, date and time" in turn.reply
    assert state == {"name": "Ravi Kumar"}

    turn, state = process_booking_message(
        llm, db_session, "s1", "ravi@example.com, tomorrow 10:30", [], state
    )
    assert turn is not None and turn.booking is not None
    assert turn.booking.email == "ravi@example.com"
    assert state is None


def test_invalid_json_is_retried_once(db_session: Session) -> None:
    llm = make_fake_llm(["this is not json", '{"wants_booking": false}'])

    turn, state = process_booking_message(llm, db_session, "s1", "what is booking?", [], None)

    assert turn is None
    assert mocked_create(llm).call_count == 2
