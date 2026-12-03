import re
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

from pydantic import BaseModel, EmailStr, Field, TypeAdapter, ValidationError, model_validator
from sqlalchemy.orm import Session

from app.database import Booking
from app.llm import GroqClient, Message

REQUIRED_FIELDS = ["name", "email", "date", "time"]
FIELD_LABELS = {"name": "full name", "email": "email address", "date": "date", "time": "time"}


BOOKING_KEYWORDS = re.compile(r"\b(book|booking|schedule|interview|appointment|slot)\b", re.I)

EXTRACT_PROMPT = """You extract interview booking details from a chat.
Today is {today}. A booking is {status}.
Reply with a JSON object with exactly these keys:
  "wants_booking": true if the user wants to book an interview or is giving details for one,
  "cancel": true if the user wants to stop or cancel the booking,
  "name": the person's full name or null,
  "email": email address or null,
  "date": date as YYYY-MM-DD or null (convert words like "tomorrow" or "next Monday"),
  "time": time as 24-hour HH:MM or null.
Only fill in values stated in the user's latest message. Use null for anything else."""


class BookingExtraction(BaseModel):
    """Shape of the JSON I ask Groq for."""

    wants_booking: bool = False
    cancel: bool = False
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


class BookingDetails(BaseModel):
    """A complete, valid booking. Used as the last check before saving."""

    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    date: date
    time: time

    @model_validator(mode="after")
    def must_be_in_future(self) -> "BookingDetails":
        if datetime.combine(self.date, self.time) <= datetime.now():
            raise ValueError("the interview must be in the future")
        return self


@dataclass
class BookingTurn:
    reply: str
    booking: Booking | None = None


_email_adapter: TypeAdapter[EmailStr] = TypeAdapter(EmailStr)


def looks_like_booking(message: str) -> bool:
    return bool(BOOKING_KEYWORDS.search(message))


def clean_field(field: str, value: str | None, today: date) -> tuple[str | None, str | None]:
    """Validate one extracted value. Returns (clean value, error message)."""
    if value is None or not str(value).strip():
        return None, None
    value = str(value).strip()
    try:
        if field == "name":
            if len(value) < 2:
                return None, "That name looks too short."
            return value, None
        if field == "email":
            return str(_email_adapter.validate_python(value)), None
        if field == "date":
            parsed_date = date.fromisoformat(value)
            if parsed_date < today:
                return None, f"{parsed_date:%d %B %Y} is in the past, please pick a future date."
            return parsed_date.isoformat(), None
        if field == "time":
            return datetime.strptime(value, "%H:%M").strftime("%H:%M"), None
    except (ValueError, ValidationError):
        return None, f"I couldn't understand '{value}' as a valid {FIELD_LABELS[field]}."
    return None, None


def extract_fields(
    llm: GroqClient, message: str, history: list[dict[str, str]], in_progress: bool
) -> BookingExtraction:
    today = date.today()
    system = EXTRACT_PROMPT.format(
        today=f"{today:%A}, {today.isoformat()}",
        status="in progress" if in_progress else "not in progress",
    )
    last_assistant = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
    user = f"Assistant's last message: {last_assistant[:300]}\nUser's latest message: {message}"
    messages: list[Message] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return llm.chat_json(messages, BookingExtraction)


def missing_fields(state: dict[str, Any]) -> list[str]:
    return [f for f in REQUIRED_FIELDS if not state.get(f)]


def ask_for_missing(missing: list[str]) -> str:
    labels = [FIELD_LABELS[f] for f in missing]
    if len(labels) == 1:
        needed = labels[0]
    else:
        needed = ", ".join(labels[:-1]) + " and " + labels[-1]
    return f"To book your interview I still need your {needed}."


def save_booking(db: Session, session_id: str, details: BookingDetails) -> Booking:
    booking = Booking(
        session_id=session_id,
        name=details.name,
        email=str(details.email),
        interview_date=details.date,
        interview_time=details.time,
    )
    db.add(booking)
    db.commit()
    db.refresh(booking)
    return booking


def process_booking_message(
    llm: GroqClient,
    db: Session,
    session_id: str,
    message: str,
    history: list[dict[str, str]],
    state: dict[str, Any] | None,
) -> tuple[BookingTurn | None, dict[str, Any] | None]:
    """Handle one message as part of the booking flow.

    Returns (turn, new_state). turn is None when the message isn't about booking,
    so the caller should answer it as a normal question. new_state is None when no
    booking is in progress any more (finished, cancelled, or never started).
    """
    in_progress = state is not None
    extraction = extract_fields(llm, message, history, in_progress)

    if extraction.cancel and in_progress:
        return BookingTurn("No problem, I've cancelled the booking."), None

    found_any = any([extraction.name, extraction.email, extraction.date, extraction.time])
    if not extraction.wants_booking and not found_any:
        return None, state

    state = dict(state or {})
    errors: list[str] = []
    today = date.today()
    for field in REQUIRED_FIELDS:
        value, error = clean_field(field, getattr(extraction, field), today)
        if value:
            state[field] = value
        if error:
            errors.append(error)

    missing = missing_fields(state)
    if missing:
        return BookingTurn(" ".join(errors + [ask_for_missing(missing)])), state

    try:
        details = BookingDetails.model_validate(state)
    except ValidationError:
        state.pop("time")
        return BookingTurn("That time has already passed today. What time works for you?"), state

    booking = save_booking(db, session_id, details)
    reply = (
        f"Done! Your interview is booked for {details.date:%A, %d %B %Y} at "
        f"{details.time:%H:%M} under the name {details.name} ({details.email}). "
        f"Booking ID: {booking.id}."
    )
    return BookingTurn(reply, booking), None
