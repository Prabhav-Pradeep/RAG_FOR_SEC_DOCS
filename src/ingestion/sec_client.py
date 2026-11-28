"""
SEC requires every automated request to identify the caller with a name and a contact email
in the User-Agent header (https://www.sec.gov/os/accessing-edgar-data).

The value is read from the SEC_USER_AGENT environment variable (put it in .env, which is
git-ignored), so no personal contact details live in the source code.
"""
import os

from dotenv import load_dotenv

load_dotenv()


def sec_header() -> dict:
    """Headers for SEC requests. Fails fast with a clear message if SEC_USER_AGENT isn't set."""
    user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise RuntimeError(
            "SEC_USER_AGENT is not set. Add a line like\n"
            '    SEC_USER_AGENT="Your Name your.email@example.com"\n'
            "to the .env file in the project root (SEC requires a name and contact email)."
        )
    return {"User-Agent": user_agent}
