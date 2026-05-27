import numpy as np
from keras.models import load_model

# Load the trained AI violence detection model
model = load_model("model/violence_model_mobilenet.h5")

def detect_violence(frame):

    try:
        # Normalize pixel values from 0-255 to 0-1
        frame = frame / 255.0

        # Convert frame shape for AI model input
        # Final shape becomes: (1, 224, 224, 3)
        reshaped = np.expand_dims(frame, axis=0)

        # Predict violence probability
        prediction = model.predict(reshaped, verbose=0)[0][0]

        # Set detection threshold
        threshold = 0.65

        # Decide prediction label
        if prediction > threshold:
            label = "Violence"
            confidence = prediction
        else:
            label = "Non-Violence"
            confidence = 1 - prediction

        # Return prediction result
        return label, float(confidence)

    except Exception as e:

        # Print error if prediction fails
        print("Prediction Error:", e)

        # Return safe default value
        return "Non-Violence", 0.0
