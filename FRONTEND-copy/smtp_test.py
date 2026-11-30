
import os
import smtplib
import ssl
from dotenv import load_dotenv

load_dotenv(".env", override=True)

host = os.getenv("SMTP_HOST")
port = int(os.getenv("SMTP_PORT", "587"))
username = os.getenv("SMTP_USERNAME")
password = os.getenv("SMTP_PASSWORD")

try:
    print("1. Connecting to Gmail...")
    smtp = smtplib.SMTP(host, port, timeout=30)
    print("SUCCESS: Connected")

    print("2. Checking SMTP greeting...")
    smtp.ehlo()
    print("SUCCESS: EHLO")

    print("3. Starting TLS...")
    smtp.starttls(context=ssl.create_default_context())
    smtp.ehlo()
    print("SUCCESS: TLS established")

    print("4. Checking Gmail authentication...")
    smtp.login(username, password)
    print("SUCCESS: Gmail login")

    smtp.quit()
    print("ALL TESTS PASSED")

except Exception as e:
    print("\nFAILED AT ONE OF THE ABOVE STEPS")
    print("Error type:", type(e).__name__)
    print("Error:", str(e))
