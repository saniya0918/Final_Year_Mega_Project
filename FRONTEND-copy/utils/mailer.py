import os
import smtplib
from email.message import EmailMessage


def _smtp_settings():
    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_username = os.getenv("SMTP_USERNAME")
    smtp_password = os.getenv("SMTP_PASSWORD")
    mail_from = os.getenv("MAIL_FROM", smtp_username or "")
    use_tls = os.getenv("SMTP_USE_TLS", "true").lower() != "false"

    if not all([smtp_host, smtp_username, smtp_password, mail_from]):
        raise RuntimeError(
            "Email service is not configured. Set SMTP_HOST, SMTP_PORT, "
            "SMTP_USERNAME, SMTP_PASSWORD, and MAIL_FROM in .env."
        )

    return smtp_host, smtp_port, smtp_username, smtp_password, mail_from, use_tls


def _send_message(message: EmailMessage) -> None:
    smtp_host, smtp_port, smtp_username, smtp_password, _, use_tls = _smtp_settings()

    with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as smtp:
        if use_tls:
            smtp.starttls()
        smtp.login(smtp_username, smtp_password)
        smtp.send_message(message)


def send_otp_email(recipient_email: str, otp_code: str) -> None:
    _, _, _, _, mail_from, _ = _smtp_settings()

    message = EmailMessage()
    message["Subject"] = "Your CardioClue OTP"
    message["From"] = mail_from
    message["To"] = recipient_email
    message.set_content(
        "Your CardioClue OTP is "
        f"{otp_code}. It will be required to continue your login."
    )
    _send_message(message)


def send_report_email(recipient_email: str, patient_name: str, report_path: str, risk_result: str) -> None:
    _, _, _, _, mail_from, _ = _smtp_settings()

    message = EmailMessage()
    message["Subject"] = "Your CardioClue Health Report"
    message["From"] = mail_from
    message["To"] = recipient_email
    message.set_content(
        f"Hello {patient_name},\n\n"
        f"Your latest CardioClue report is attached.\n"
        f"Current risk assessment: {risk_result}.\n\n"
        "Please review the PDF attachment for the full summary."
    )

    with open(report_path, "rb") as report_file:
        message.add_attachment(
            report_file.read(),
            maintype="application",
            subtype="pdf",
            filename=os.path.basename(report_path),
        )

    _send_message(message)
