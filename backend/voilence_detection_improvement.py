import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time

# Load pre-trained model
model = load_model('models/violence_detection_model.h5')

# Define the function to smooth predictions
def smooth_predictions(predictions, window_size=5):
    """
    Apply a moving average filter to smooth predictions over a certain window size.
    """
    smoothed = np.copy(predictions)
    for i in range(len(predictions)):
        start_idx = max(0, i - window_size + 1)
        smoothed[i] = np.mean(predictions[start_idx:i+1])
    return smoothed

# Define the function for video stream processing with delayed alert
def process_video_stream(video_source=0, alert_delay=4, consecutive_frames=5):
    """
    Capture video stream, make predictions at each frame,
    and apply a delay before sending an alert.
    """
    # Start video capture
    cap = cv2.VideoCapture(video_source)
    
    # Set up a prediction list for smoothing and tracking
    predictions = []
    violence_count = 0  # To count the number of consecutive violence frames
    window_size = 5  # Moving average window size for smoothing
    alert_sent = False  # Flag to prevent sending multiple alerts

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Pre-process frame for model prediction
        frame_resized = cv2.resize(frame, (224, 224))
        frame_normalized = frame_resized / 255.0
        frame_expanded = np.expand_dims(frame_normalized, axis=0)
        
        # Get the prediction from the model
        prediction = model.predict(frame_expanded)
        predictions.append(prediction[0][0])  # Assuming binary classification
        
        # Smooth the predictions
        smoothed_predictions = smooth_predictions(predictions, window_size)
        
        # Check if the latest prediction indicates violence
        if smoothed_predictions[-1] > 0.5:
            violence_count += 1
        else:
            violence_count = 0
        
        # Check if violence is detected for a certain number of consecutive frames
        if violence_count >= consecutive_frames and not alert_sent:
            label = "Violence Detected"
            color = (0, 0, 255)  # Red color for violence
            send_alert()  # Send the alert after the delay
            alert_sent = True  # Flag to ensure only one alert is sent
            
        elif violence_count < consecutive_frames:
            label = "No Violence"
            color = (0, 255, 0)  # Green color for no violence
        
        # Display the result on the video frame
        cv2.putText(frame, f"{label}: {smoothed_predictions[-1]:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("Violence Detection", frame)
        
        # Break if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Reset alert flag after alert_delay seconds
        if alert_sent and time.time() - start_time >= alert_delay:
            alert_sent = False  # Reset the flag after the specified delay
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

def send_alert():
    """
    Send an SMS alert if violence is detected.
    """
    account_sid = 'ACf2d442c71c6a9948dd39509e88997ef2'
    auth_token = '7108e47ca340c8936799bec123016c68'
    client = Client(account_sid, auth_token)
    
    # Send alert message
    message = client.messages.create(
        body="⚠️ Violence detected! Immediate action required.",
        from_='+1 478 276 5913',  # Your Twilio verified number
        to='+918431225839'  # Recipient's verified number
    )
    
    print(f"🚨 Alert Sent: {message.sid}")
