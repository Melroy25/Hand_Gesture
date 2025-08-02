import cv2
import mediapipe as mp
import pyautogui
import math
import time

# Initialize mediapipe and camera
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.75)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# Screen size
screen_width, screen_height = pyautogui.size()

# Faster gesture detection
gesture_cooldown = 0.3  # Reduced cooldown for faster response
last_gesture_time = time.time()

# Previous position
prev_x, prev_y = 0, 0

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(img, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)

        # Use landmark 8: tip of index finger for faster response
        lm = hand_landmarks.landmark[8]
        x, y = int(lm.x * w), int(lm.y * h)

        # Draw pointer
        cv2.circle(img, (x, y), 15, (0, 255, 255), cv2.FILLED)

        # Movement detection
        dx = x - prev_x
        dy = y - prev_y
        distance = math.hypot(dx, dy)

        # Trigger gesture if enough time passed and hand moved significantly
        if time.time() - last_gesture_time > gesture_cooldown and distance > 12:
            if abs(dx) > abs(dy):
                if dx > 0:
                    pyautogui.press('right')
                    print("RIGHT")
                else:
                    pyautogui.press('left')
                    print("LEFT")
            else:
                if dy > 0:
                    pyautogui.press('down')
                    print("DOWN")
                else:
                    pyautogui.press('up')
                    print("UP")
            last_gesture_time = time.time()

        # Update previous position
        prev_x, prev_y = x, y

    cv2.imshow("Fast Hand Gesture Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
