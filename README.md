# AI Smart Sleep Alarm

<p align="center">
  <img src="assets/icons/banner.png" alt="AI Smart Sleep Alarm Banner" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-4.8+-green?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/CustomTkinter-5.2+-purple?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/SQLite-Database-orange?style=for-the-badge&logo=sqlite&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>
</p>

<p align="center">
  A real-time AI-powered desktop application that monitors your eyes via webcam and triggers an alarm the moment you fall asleep — built for drivers, students, and anyone who needs to stay alert.
</p>

---

## Screenshots

| Dashboard | Analytics | Settings |
|-----------|-----------|----------|
| ![Dashboard](<img width="1920" height="1080" alt="Screenshot (37)" src="https://github.com/user-attachments/assets/61560955-b5dc-41b9-a62a-6bbc4da88554" />
) | ![Analytics](<img width="1920" height="1080" alt="Screenshot (36)" src="https://github.com/user-attachments/assets/ff4d35d9-80e6-41ff-a60a-de264721938f" />
) | ![Settings](<img width="1920" height="1080" alt="Screenshot (38)" src="https://github.com/user-attachments/assets/3fe3b4ff-3301-4f27-a77b-0a156f0546e9" />
) |

---

## Features

###  Real-Time Eye Monitoring
- Detects face and eyes using **OpenCV Haar Cascades** — works offline, no model downloads
- Calculates **Eye Aspect Ratio (EAR)** to determine if eyes are open or closed
- Tracks blink frequency and sustained eye closure
- Face memory system — closing eyes doesn't lose face tracking

###  Sleep Detection State Machine
| State | Condition | Action |
|-------|-----------|--------|
| **AWAKE** | Eyes open | Monitor continuously |
| **DROWSY** | Eyes closed > 1.5s | Visual warning |
| **SLEEPING** | Eyes closed > 3.0s | Alarm triggered |
| **ABSENT** | No face detected | Alert displayed |

###  Smart Alarm System
- 6 built-in synthesised alarm sounds: beep, siren, buzzer, chime, klaxon, digital
- Automatic volume escalation — gets louder the longer you sleep
- Emergency alarm mode (maximum volume burst)
- Optional voice warning via text-to-speech
- Alarm stops automatically when you open your eyes

###  Dashboard
- Live camera feed with face/eye detection overlay
- Real-time EAR value and Eye Openness bar
- Session timer and statistics (sleep events, drowsy events, alarm count, quality score)
- Screenshot capture

###  Analytics
- Weekly sleep event bar charts
- Daily state breakdown pie chart
- AI-generated sleep improvement suggestions
- All data stored in local **SQLite** database

###  Settings
- EAR sensitivity slider (1–5 levels)
- Sleep & drowsy detection thresholds
- Alarm sound selection with live preview
- Volume control
- Camera index selection
- Dark / Light theme toggle

###  Reports
- Session history table
- Export reports to **PDF**
- Export reports to **CSV**

---

##  Getting Started

### Prerequisites
- Python 3.12 or higher
- A working webcam

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/AI_Sleep_Alarm.git
cd AI_Sleep_Alarm
```

**2. Create a virtual environment**
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac / Linux
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the application**
```bash
python main.py
```

---

##  Requirements

```
opencv-python>=4.8.0
numpy>=1.24.0
customtkinter>=5.2.0
pygame>=2.5.0
matplotlib>=3.7.0
Pillow>=10.0.0
scipy>=1.11.0
fpdf2>=2.7.0
```

> **Note:** MediaPipe is listed in the original requirements but is **not required** — the app uses OpenCV Haar Cascades which are bundled with `opencv-python` and work on all Python versions including 3.14.

---

##  Project Structure

```
AI_Sleep_Alarm/
│
├── main.py               # Entry point
├── gui.py                # Full CustomTkinter GUI (Dashboard, Analytics, Settings, Reports)
├── sleep_detector.py     # OpenCV face/eye detection + EAR state machine
├── alarm.py              # Pygame sound synthesis + alarm logic
├── database.py           # SQLite database operations
├── analytics.py          # Charts, reports, AI suggestions
├── settings.py           # Typed settings with SQLite persistence
│
├── assets/
│   └── icons/            # App icons and screenshots
│
├── reports/              # Auto-generated PDF/CSV reports saved here
├── screenshots/          # In-app screenshots saved here
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

##  How It Works

```
Webcam Frame
     │
     ▼
Face Detection (Haar Cascade)
     │
     ├── No face → ABSENT (face memory for 2s)
     │
     └── Face found
              │
              ▼
         Eye Detection (inside face ROI)
              │
              ├── 2 eyes → EAR ≈ 0.35 (open)
              ├── 1 eye  → EAR ≈ 0.17
              └── 0 eyes → EAR ≈ 0.00 (closed)
                           │
                           ▼
                    EAR < 0.10 threshold?
                           │
                    ┌──────┴──────┐
                   YES            NO
                    │              │
               Start timer      AWAKE
                    │
              ┌─────┴─────┐
           >1.5s        >3.0s
              │              │
           DROWSY        SLEEPING
                             │
                          ALARM
```

---

## Configuration

You can adjust detection sensitivity in the **Settings** tab:

| Setting | Default | Description |
|---------|---------|-------------|
| EAR Threshold | 0.10 | Lower = more sensitive to eye closure |
| Drowsy Threshold | 1.5s | Time before drowsy state |
| Sleep Threshold | 3.0s | Time before alarm triggers |
| Sensitivity | 3 (Medium) | Quick preset for threshold adjustment |

---

##  Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.12+** | Core language |
| **OpenCV** | Face & eye detection via Haar cascades |
| **CustomTkinter** | Modern dark/light UI framework |
| **Pygame** | Real-time synthesised alarm sounds |
| **SQLite3** | Local session & event logging |
| **Matplotlib** | Analytics charts |
| **NumPy** | Signal processing & sound synthesis |
| **Pillow** | Image handling for GUI |
| **SciPy** | EAR distance calculations |
| **fpdf2** | PDF report generation |

---

##  Troubleshooting

**Camera not opening**
```bash
# Try a different camera index in Settings (0, 1, 2)
# Make sure no other app is using the camera
```

**No sound / alarm not triggering**
```bash
# Reset saved settings in terminal:
python -c "import database as db; db.init_db(); db.set_setting('sleep_threshold', '3.0'); db.set_setting('drowsy_threshold', '1.5')"
```

**Pygame stereo error**
The app automatically handles mono/stereo mixer differences — this is fixed in `alarm.py`.

**mediapipe not found**
mediapipe is not required. The app uses OpenCV cascades. You can safely remove it from requirements.

---

##  License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

##  Author

Built as an AI/ML computer vision portfolio project.  
Feel free to fork, star , and contribute!

---

<p align="center">
  Made with love and Python
</p>
