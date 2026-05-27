import random

def detect_violence(frame):

    # Random demo prediction
    if random.randint(1, 20) == 1:
        return "Violence", 0.78

    return "Non-Violence", 0.95