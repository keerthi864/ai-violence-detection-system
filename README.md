# AI Violence Detection System

A real-time AI-powered surveillance system that detects violent activities using Deep Learning, OpenCV, Flask, and MobileNet.

## Features
- Real-time webcam monitoring
- Violence detection using AI
- Screenshot capture
- Alert system integration
- Modern web interface

## Technologies Used
- Python
- Flask
- OpenCV
- TensorFlow/Keras
- MobileNet
- Twilio API

## Installation

```bash
pip install -r requirements.txt
python app.py
```

## Future Improvements
- Email alerts
- Cloud deployment
- Multi-camera support
- Improved model accuracy

## Security Note
Before uploading to GitHub, replace Twilio credentials in `alert_system.py` with placeholder values.

Example:

```python
account_sid = "YOUR_TWILIO_SID"
auth_token = "YOUR_TWILIO_AUTH_TOKEN"
```