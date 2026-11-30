
import smtplib
import ssl

try:
    print("Connecting to Gmail...")

    with smtplib.SMTP_SSL(
        "smtp.gmail.com",
        465,
        context=ssl.create_default_context(),
        timeout=30
    ) as server:

        server.ehlo()
        print("Connected successfully")

        print("Testing AUTH PLAIN handshake...")

        code, response = server.docmd("AUTH", "PLAIN")

        print("Response code:", code)
        print("Response:", response.decode(errors="replace")
              if isinstance(response, bytes) else response)

        if code == 334:
            print("AUTH PLAIN handshake accepted")

        elif code == 535:
            print("Gmail rejected authentication")

        else:
            print("Unexpected authentication response")

except Exception as e:
    print("FAILED:", type(e).__name__, str(e))
