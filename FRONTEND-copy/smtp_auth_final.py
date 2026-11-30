
import os
import smtplib
import ssl
from dotenv import load_dotenv

load_dotenv(".env", override=True)

username = os.getenv("SMTP_USERNAME")
password = os.getenv("SMTP_PASSWORD")

try:
    print("Connecting to Gmail SSL...")

    with smtplib.SMTP_SSL(
        "smtp.gmail.com",
        465,
        context=ssl.create_default_context(),
        timeout=30
    ) as server:

        server.ehlo()
        print("SSL connection successful")

        print("Testing challenge-response authentication...")

        server.login(
            username,
            password,
            initial_response_ok=False
        )

        print("GMAIL AUTHENTICATION SUCCESSFUL!")

except Exception as e:
    print("AUTHENTICATION FAILED")
    print("Error type:", type(e).__name__)
    print("Error:", str(e))
