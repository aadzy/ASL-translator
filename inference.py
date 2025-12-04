import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3
import threading

# --- 1. SETUP ---
engine = pyttsx3.init()

def speak_func(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

mp_holistic = mp.solutions.holistic 
mp_drawing = mp.solutions.drawing_utils

# ACTIONS MUST MATCH YOUR TRAINING EXACTLY
actions = np.array(['Hello', 'Thank you', 'I love you', '67'])
model = load_model('action.h5')

# --- 2. BUTTON VARIABLES ---
is_reading = False 
button_start = [480, 50, 620, 100] 
button_stop  = [480, 120, 620, 170]

def mouse_click(event, x, y, flags, param):
    global is_reading, sequence
    if event == cv2.EVENT_LBUTTONDOWN:
        if button_start[0] < x < button_start[2] and button_start[1] < y < button_start[3]:
            is_reading = True
            sequence = [] 
            print("System STARTED")
        elif button_stop[0] < x < button_stop[2] and button_stop[1] < y < button_stop[3]:
            is_reading = False
            print("System STOPPED")

# --- 3. HELPER FUNCTIONS ---
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
    image.flags.writeable = False                  
    results = model.process(image)                 
    image.flags.writeable = True                   
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) 
    return image, results

def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)) 
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)) 

def extract_keypoints(results):
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([lh, rh])

# --- NEW: TEXT WRAPPING FUNCTION ---
def draw_text_wrapped(img, text, position, font, scale, color, thickness, max_width):
    words = text.split(' ')
    lines = []
    current_line = []
    
    for word in words:
        # Check size of line if we add this word
        test_line = ' '.join(current_line + [word])
        (width, height), _ = cv2.getTextSize(test_line, font, scale, thickness)
        
        if width < max_width:
            current_line.append(word)
        else:
            lines.append(' '.join(current_line))
            current_line = [word]
    lines.append(' '.join(current_line))
    
    # Draw each line
    x, y = position
    for line in lines:
        cv2.putText(img, line, (x, y), font, scale, color, thickness, cv2.LINE_AA)
        y += height + 10 # Move down for next line

# --- 4. MAIN LOOP ---
sequence = []
sentence = []
predictions = []
threshold = 0.6
current_action = "..."
current_conf = 0.0

cap = cv2.VideoCapture(0)
window_name = 'Sign Language Translator (Exhibition Mode)'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(window_name, mouse_click)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        image = frame.copy()

        # 2. AI Logic
        if is_reading:
            image, results = mediapipe_detection(frame, holistic)
            draw_styled_landmarks(image, results)
            
            # --- THE FIX STARTS HERE ---
            # Check if hands are present
            hands_present = results.left_hand_landmarks or results.right_hand_landmarks

            if not hands_present:
                # Check if hands are present
                hands_present = results.left_hand_landmarks or results.right_hand_landmarks

                if not hands_present:
                    # 1. Show Warning
                    cv2.putText(image, 'SHOW HANDS', (200, 300), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4, cv2.LINE_AA)
                    
                    # 2. Clear Buffer
                    sequence = [] 

                    # 3. NEW: Reset Live Stats immediately
                    current_action = "..."
                    current_conf = 0.0
                
                            
            else:
                # ONLY run this if hands ARE present
                keypoints = extract_keypoints(results)
                sequence.append(keypoints)
                sequence = sequence[-30:]
                
                if len(sequence) == 30:
                    res = model.predict(np.expand_dims(sequence, axis=0))[0]
                    # ... (rest of your prediction logic) ...
                    predictions.append(np.argmax(res))
                    current_action = actions[np.argmax(res)]
                    current_conf = res[np.argmax(res)]
                    
                    if np.unique(predictions[-10:])[0]==np.argmax(res): 
                        if res[np.argmax(res)] > threshold: 
                            if len(sentence) > 0: 
                                if actions[np.argmax(res)] != sentence[-1]:
                                    sentence.append(actions[np.argmax(res)])
                            else:
                                sentence.append(actions[np.argmax(res)])
            # --- THE FIX ENDS HERE ---
        else:
            current_action = "..."
            current_conf = 0.0

        # 3. Draw UI
        # Increase border height to 120 to fit wrapped text
        image = cv2.copyMakeBorder(image, 120, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0,0,0))

        # Buttons
        cv2.rectangle(image, (button_start[0], button_start[1]), (button_start[2], button_start[3]), (0, 255, 0), -1)
        cv2.putText(image, 'START', (button_start[0]+25, button_start[1]+35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(image, (button_stop[0], button_stop[1]), (button_stop[2], button_stop[3]), (0, 0, 255), -1)
        cv2.putText(image, 'STOP', (button_stop[0]+30, button_stop[1]+35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw SENTENCE Label
        cv2.putText(image, 'SENTENCE:', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw Wrapped Text (Max width 400 pixels before wrapping)
        full_text = ' '.join(sentence)
        draw_text_wrapped(image, full_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, 400)

        # Live Prediction
        text_color = (0, 255, 0) if current_conf > threshold else (0, 0, 255)
        live_text = f"Live: {current_action} ({int(current_conf * 100)}%)"
        cv2.putText(image, live_text, (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)
        
        # Fullscreen
        cv2.setWindowProperty(window_name, cv2.WINDOW_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(window_name, image)

        # Keys
        keys = cv2.waitKey(10)
        if keys & 0xFF == ord('q'): break
        if keys & 0xFF == ord('r'): sentence = []
        if keys & 0xFF == ord('s'): 
             if len(sentence) > 0:
                t = threading.Thread(target=speak_func, args=(' '.join(sentence),))
                t.start()

    cap.release()
    cv2.destroyAllWindows()