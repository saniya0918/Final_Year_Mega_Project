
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

        print("Connected successfully")
        code, response = server.ehlo()

        print("EHLO status:", code)
        print("SMTP capabilities:")

        for key, value in server.esmtp_features.items():
            if key == "auth":
                print("AUTH methods:", value)
            else:
                print(key, value)

except Exception as e:
    print(type(e).__name__, str(e))
