# ✋ Hand Gesture Drawing App

A real-time hand tracking application that lets you draw on screen using hand gestures. Built with OpenCV and MediaPipe.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.33-orange)

## 🎮 Gesture Controls

| Gesture | Action |
|---------|--------|
| ☝️ Index finger only | Draw on screen |
| 👍 Thumbs up | Cycle through colors |
| ✋ Open palm + swipe left/right | Erase canvas |
| `q` key | Quit application |

## 🎨 Available Colors

Red → Green → Blue → Purple → Yellow → White (cycles with thumbs up)

## 📋 Prerequisites

- Python 3.8 or higher
- A webcam

## 🚀 Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/hand-gesture-drawing.git
   cd hand-gesture-drawing
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app**
   ```bash
   python hand_draw.py
   ```

   On the first run, the app will automatically download the MediaPipe hand landmarker model (~10MB).

## 📁 Project Structure

```
hand-gesture-drawing/
├── hand_draw.py         # Main application
├── requirements.txt     # Python dependencies
└── README.md
```

## 🛠️ How It Works

1. The webcam captures video frames in real time
2. MediaPipe's Hand Landmarker detects 21 hand landmarks
3. Finger positions are analyzed to determine the current gesture
4. Based on the gesture, the app draws, changes color, or erases
5. The drawing canvas is overlaid on the live video feed

## 💡 Tips

- Keep your hand clearly visible in the camera frame
- For drawing, raise only your index finger and keep other fingers closed
- For erasing, open your full palm and move it left or right
- Hold thumbs up briefly to switch colors — there's a 1-second cooldown to prevent rapid switching
- The current color is shown as a swatch in the top-right corner

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not detected | Make sure your webcam is connected and not used by another app |
| Hand not tracking | Ensure good lighting and keep your hand within the camera frame |
| Erase not working | Open all 5 fingers fully and swipe horizontally |
| Model download fails | Check your internet connection or manually download from [MediaPipe Models](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) and place it in the project folder |

## 📄 License

This project is licensed under the MIT License.
