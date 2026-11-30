
import os
import smtplib
import ssl
from dotenv import load_dotenv

load_dotenv(".env", override=True)

host = "smtp.gmail.com"
port = 465
username = os.getenv("SMTP_USERNAME")
password = os.getenv("SMTP_PASSWORD")

try:
    print("1. Connecting using Gmail SSL...")

    context = ssl.create_default_context()

    with smtplib.SMTP_SSL(
        host,
        port,
        context=context,
        timeout=30
    ) as server:

        print("2. SSL connection successful")
        print("3. Testing Gmail authentication...")

        server.login(username, password)

        print("4. Gmail authentication successful!")
        print("SMTP SSL TEST PASSED")

except Exception as e:
    print("SMTP SSL TEST FAILED")
    print("Error:", type(e).__name__, str(e))
