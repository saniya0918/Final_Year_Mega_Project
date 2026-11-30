
import os
import smtplib
import ssl
from dotenv import load_dotenv

load_dotenv(".env", override=True)

username = os.getenv("SMTP_USERNAME")
password = os.getenv("SMTP_PASSWORD")

try:
    print("Connecting to Gmail...")

    with smtplib.SMTP_SSL(
        "smtp.gmail.com",
        465,
        context=ssl.create_default_context(),
        timeout=30
    ) as smtp:

        smtp.ehlo()
        print("Connected successfully")

        print("Authenticating using Python built-in login...")

        smtp.login(username, password)

        print("GMAIL AUTHENTICATION SUCCESSFUL!")

except Exception as e:
    print("AUTHENTICATION FAILED")
    print(type(e).__name__, str(e))
