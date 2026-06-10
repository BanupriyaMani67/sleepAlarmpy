import sys
print("Python:", sys.version)
print()

# Test 1: OpenCV camera
print("--- Testing Camera ---")
try:
    import cv2
    for i in range(3):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            print(f"Camera index {i}: OK, frame={frame is not None}")
            cap.release()
        else:
            print(f"Camera index {i}: NOT FOUND")
except Exception as e:
    print("OpenCV ERROR:", e)

print()

# Test 2: MediaPipe
print("--- Testing MediaPipe ---")
try:
    import mediapipe as mp
    print("mediapipe version:", mp.__version__)
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        print("Tasks API: OK")
    except Exception as e:
        print("Tasks API ERROR:", e)
    try:
        sol = mp.solutions.face_mesh
        print("solutions API: OK")
    except Exception as e:
        print("solutions API ERROR:", e)
except Exception as e:
    print("mediapipe import ERROR:", e)

print()

# Test 3: Pygame sound
print("--- Testing Sound ---")
try:
    import pygame
    import numpy as np
    pygame.mixer.pre_init(44100, -16, 1, 512)
    pygame.mixer.init()
    info = pygame.mixer.get_init()
    print("Mixer init:", info)
    channels = info[2]
    n = 22050
    t = np.linspace(0, 0.5, n)
    wave = (np.sin(2 * 3.14159 * 880 * t) * 32000).astype(np.int16)
    if channels == 2:
        wave = np.column_stack((wave, wave))
    sound = pygame.sndarray.make_sound(wave)
    sound.play()
    import time; time.sleep(0.6)
    print("Sound: OK - did you hear a beep?")
except Exception as e:
    print("Sound ERROR:", e)

print()
print("--- Done ---")
