
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_core.tools import tool


# 1. Configure Google Calendar authentication.
BASE_DIR = Path(__file__).resolve().parent

CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

# Permission to read and create calendar events.
SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

# Use Sri Lankan time for scheduling.
TIME_ZONE = ZoneInfo("Asia/Colombo")


# 2. Authenticate and connect to Google Calendar.
def get_calendar_service():

    # Check that the downloaded OAuth credentials exist.
    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError("credentials.json was not found.")

    credentials = None

    # Reuse previously saved authorization if available.
    if TOKEN_FILE.exists():
        credentials = Credentials.from_authorized_user_file(
            str(TOKEN_FILE), SCOPES
        )

    # Obtain or refresh authorization when needed.
    if not credentials or not credentials.valid:

        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())

        else:
            # Open the browser for the user's Google authorization.
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )

            credentials = flow.run_local_server(port=0)

        # Save the authorization token for future sessions.
        TOKEN_FILE.write_text(
            credentials.to_json(),
            encoding="utf-8"
        )

    # Return an authenticated Google Calendar API client.
    return build("calendar", "v3", credentials=credentials)


# 3. TOOL 1: Retrieve today's calendar events.
@tool
def get_today_events() -> str:
    """Retrieve today's events from the user's Google Calendar."""

    # Determine today's start and end in Sri Lankan time.
    today = datetime.now(TIME_ZONE)

    start_of_day = today.replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    end_of_day = start_of_day + timedelta(days=1)

    # Connect to Google Calendar.
    service = get_calendar_service()

    # Request events scheduled within today's date.
    result = service.events().list(
        calendarId="primary",
        timeMin=start_of_day.isoformat(),
        timeMax=end_of_day.isoformat(),
        singleEvents=True,
        orderBy="startTime",
        maxResults=100
    ).execute()

    events = result.get("items", [])

    if not events:
        return f"No events found for {today.date()}."

    # Format the event details for the agent.
    event_details = []

    for event in events:
        title = event.get("summary", "Untitled event")
        start = event.get("start", {})

        if "dateTime" in start:
            event_time = datetime.fromisoformat(
                start["dateTime"].replace("Z", "+00:00")
            )

            time_text = event_time.astimezone(TIME_ZONE).strftime(
                "%I:%M %p"
            )
        else:
            time_text = "All day"

        event_details.append(f"{time_text} - {title}")

    return (
        f"Calendar events for {today.date()}:\n"
        + "\n".join(event_details)
    )


# 4. TOOL 2: Create a Google Calendar event.
@tool
def create_calendar_event(
    title: str,
    start_time: str,
    end_time: str,
    description: str = ""
) -> str:
    """Create a Google Calendar event.

    Times must use Sri Lankan local time:
    YYYY-MM-DDTHH:MM
    """

    # Validate the event title.
    if not title.strip():
        return "ERROR: Event title cannot be empty."

    # Convert the supplied date/time strings into datetime objects.
    try:
        start = datetime.fromisoformat(start_time)
        end = datetime.fromisoformat(end_time)

    except ValueError:
        return "ERROR: Invalid date/time format."

    # Require local times without an explicit timezone offset.
    if start.tzinfo is not None or end.tzinfo is not None:
        return "ERROR: Use local times without timezone offsets."

    # Check that the end time is after the start time.
    if end <= start:
        return "ERROR: End time must be after start time."

    # Attach the Sri Lankan timezone to both times.
    start = start.replace(tzinfo=TIME_ZONE)
    end = end.replace(tzinfo=TIME_ZONE)

    # Prepare the event using Google Calendar's expected structure.
    event = {
        "summary": title,
        "description": description,
        "start": {
            "dateTime": start.isoformat(),
            "timeZone": "Asia/Colombo"
        },
        "end": {
            "dateTime": end.isoformat(),
            "timeZone": "Asia/Colombo"
        }
    }

    # Connect to Google Calendar.
    service = get_calendar_service()

    # Create the event in the user's primary calendar.
    created_event = service.events().insert(
        calendarId="primary",
        body=event
    ).execute()

    # Return confirmation from Google's API.
    return (
        f"Event created successfully: {created_event['summary']}\n"
        f"Start: {start.strftime('%Y-%m-%d %I:%M %p')}\n"
        f"End: {end.strftime('%Y-%m-%d %I:%M %p')}\n"
        f"Event link: {created_event.get('htmlLink', 'Unavailable')}"
    )
