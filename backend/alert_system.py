
from twilio.rest import Client
import requests

def get_location():
    # Fetch the location of the server using ipinfo.io (or any other geolocation API)
    try:
        response = requests.get("https://ipinfo.io/")
        data = response.json()
        location = data.get("city", "Unknown City") + ", " + data.get("region", "Unknown Region") + ", " + data.get("country", "Unknown Country")
    except Exception as e:
        location = "Location unavailable"
        print(f"Error fetching location: {e}")
    return "Mysore, Karnataka"

def send_alert():
    location = get_location()  # Get the current location

    account_sid ='YOUR_TWILIO_SID'  # Your Twilio Account SID
    auth_token ='YOUR_TWILIO_SIDb'  # Your Twilio Auth Token
    client = Client(account_sid, auth_token)

    message = client.messages.create(
        body=f'⚠️ Violence detected! Immediate action required. Location: {location}',
        from_='TWILIO_PHONE_NUMBER',  # Your verified Twilio number (replace with your actual Twilio number)
        to='RECIPIENT_PHONE_NUMBER'     # The recipient's phone number
    )
    print(f"🚨 Alert Sent: {message.sid}")
