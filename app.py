from flask import Flask, render_template, request
from flask import send_from_directory, Response

import os
import cv2
import matplotlib.pyplot as plt
from collections import Counter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from ultralytics import YOLO

app = Flask(__name__)

# =========================================
# GLOBAL MEMORY
# =========================================

patient_events = []

# =========================================
# FOLDERS
# =========================================

UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "processed"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["PROCESSED_FOLDER"] = PROCESSED_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# =========================================
# YOLO MODEL
# =========================================

model = YOLO("yolov8n.pt")
nlp_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)


# =========================================
# GEMINI AI
# =========================================



# =========================================
# WEBCAM
# =========================================

camera = cv2.VideoCapture(0)

# =========================================
# FACE DETECTION
# =========================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_smile.xml"
)

# =========================================
# HOME PAGE
# =========================================

@app.route("/")
def home():

    return render_template("index.html")

# =========================================
# LIVE AI MONITORING
# =========================================

def generate_frames():

    while True:

        success, frame = camera.read()

        if not success:
            break

        results = model(frame)

        boxes = results[0].boxes

        activity_text = "Monitoring"
        risk_level = "Low"

        for box in boxes:

            cls = int(box.cls[0])

            if cls == 0:

                x1, y1, x2, y2 = box.xyxy[0]

                width = x2 - x1
                height = y2 - y1

                ratio = height / width

                # Standing
                if ratio > 1.5:

                    activity_text = "Standing"
                    risk_level = "Low"

                # Sitting
                elif ratio > 1.0:

                    activity_text = "Sitting"
                    risk_level = "Low"

                # Sleeping
                elif ratio > 0.45:

                    activity_text = "Sleeping / Resting"
                    risk_level = "Low"

                # Possible Fall
                else:

                    frame_height = frame.shape[0]

                    if y2 > frame_height * 0.75:

                        activity_text = "Possible Fall Detected"
                        risk_level = "High"

                    else:

                        activity_text = "Lying / Relaxing"
                        risk_level = "Medium"

        annotated_frame = results[0].plot()

        # Emotion Detection
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            1.3,
            5
        )

        emotion_text = "Neutral"

        for (fx, fy, fw, fh) in faces:

            roi_gray = gray[
                fy:fy+fh,
                fx:fx+fw
            ]

            smiles = smile_cascade.detectMultiScale(
                roi_gray,
                1.8,
                20
            )

            if len(smiles) > 0:

                emotion_text = "Happy / Smiling"

            else:

                emotion_text = "Neutral"

        # Overlay Panel
        overlay = annotated_frame.copy()

        cv2.rectangle(
            overlay,
            (10, 10),
            (560, 250),
            (0, 0, 0),
            -1
        )

        cv2.addWeighted(
            overlay,
            0.6,
            annotated_frame,
            0.4,
            0,
            annotated_frame
        )

        # Activity
        cv2.putText(
            annotated_frame,
            f"Activity: {activity_text}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            3
        )

        # Risk
        cv2.putText(
            annotated_frame,
            f"Risk Level: {risk_level}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        # Health Score
        health_score = 100

        if risk_level == "Medium":
            health_score = 70

        elif risk_level == "High":
            health_score = 40

        cv2.putText(
            annotated_frame,
            f"Health Score: {health_score}%",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

        # Emotion
        cv2.putText(
            annotated_frame,
            f"Emotion: {emotion_text}",
            (30, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            3
        )

        # Emergency Alert
        if risk_level == "High":

            cv2.putText(
                annotated_frame,
                "EMERGENCY ALERT!",
                (180, 320),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 255),
                5
            )

        ret, buffer = cv2.imencode(
            '.jpg',
            annotated_frame
        )

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )

@app.route('/video_feed')
def video_feed():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =========================================
# VIDEO UPLOAD ANALYSIS
# =========================================

@app.route("/upload", methods=["POST"])
def upload_video():

    global patient_events

    patient_events = []

    if "video" not in request.files:
        return "No File"

    file = request.files["video"]

    if file.filename == "":
        return "No Selected File"

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(filepath)

    cap = cv2.VideoCapture(filepath)

    frame_count = 0

    last_frame = None

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_count += 1

        results = model(frame)

        boxes = results[0].boxes

        activity_text = "Monitoring"
        risk_level = "Low"

        for box in boxes:

            cls = int(box.cls[0])

            if cls == 0:

                x1, y1, x2, y2 = box.xyxy[0]

                width = x2 - x1
                height = y2 - y1

                ratio = height / width

                # Standing
                if ratio > 1.5:

                    activity_text = "Standing"
                    risk_level = "Low"

                # Sitting
                elif ratio > 1.0:

                    activity_text = "Sitting"
                    risk_level = "Low"

                # Sleeping
                elif ratio > 0.45:

                    activity_text = "Sleeping / Resting"
                    risk_level = "Low"

                # Possible Fall
                else:

                    frame_height = frame.shape[0]

                    if y2 > frame_height * 0.75:

                        activity_text = "Possible Fall Detected"
                        risk_level = "High"

                    else:

                        activity_text = "Lying / Relaxing"
                        risk_level = "Medium"

        annotated_frame = results[0].plot()

        # Emotion Detection
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            1.3,
            5
        )

        emotion_text = "Neutral"

        for (fx, fy, fw, fh) in faces:

            roi_gray = gray[
                fy:fy+fh,
                fx:fx+fw
            ]

            smiles = smile_cascade.detectMultiScale(
                roi_gray,
                1.8,
                20
            )

            if len(smiles) > 0:

                emotion_text = "Happy / Smiling"

            else:

                emotion_text = "Neutral"

        timestamp = round(frame_count / 30, 2)

        # Save Event
        event = {
            "time": timestamp,
            "activity": activity_text,
            "risk": risk_level,
            "emotion": emotion_text
        }

        patient_events.append(event)

        # Overlay Panel
        overlay = annotated_frame.copy()

        cv2.rectangle(
            overlay,
            (10, 10),
            (560, 250),
            (0, 0, 0),
            -1
        )

        cv2.addWeighted(
            overlay,
            0.6,
            annotated_frame,
            0.4,
            0,
            annotated_frame
        )

        cv2.putText(
            annotated_frame,
            f"Activity: {activity_text}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            3
        )

        cv2.putText(
            annotated_frame,
            f"Risk Level: {risk_level}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        health_score = 100

        if risk_level == "Medium":
            health_score = 70

        elif risk_level == "High":
            health_score = 40

        cv2.putText(
            annotated_frame,
            f"Health Score: {health_score}%",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

        cv2.putText(
            annotated_frame,
            f"Emotion: {emotion_text}",
            (30, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            3
        )

        if risk_level == "High":

            cv2.putText(
                annotated_frame,
                "EMERGENCY ALERT!",
                (180, 320),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 255),
                5
            )

        last_frame = annotated_frame

    cap.release()

    # Save final output image
    if last_frame is not None:

        output_path = os.path.join(
            app.config["PROCESSED_FOLDER"],
            "output.jpg"
        )

        cv2.imwrite(
            output_path,
            last_frame
        )

    return f"""

    <html>

    <head>

    <title>AI Detection Result</title>

    <style>

    body {{
        background:#081b29;
        color:white;
        text-align:center;
        font-family:Arial;
    }}

    img {{
        margin-top:20px;
        border:4px solid cyan;
        border-radius:15px;
        width:80%;
    }}

    h1 {{
        color:cyan;
    }}

    button {{
        padding:15px 30px;
        font-size:18px;
        background:cyan;
        border:none;
        border-radius:10px;
        cursor:pointer;
    }}

    </style>

    </head>

    <body>

    <h1>AI Healthcare Detection Complete</h1>

    <img src='/processed/output.jpg'>

    <br><br>

    <a href='/'>
        <button>
        Back
        </button>
    </a>

    </body>

    </html>
    """

# =========================================
# ANALYTICS DASHBOARD
# =========================================

@app.route("/analytics")
def analytics():

    activities = []

    for event in patient_events:

        activities.append(
            event["activity"]
        )

    if len(activities) == 0:
        activities = ["Monitoring"]

    count = Counter(activities)

    labels = list(count.keys())

    values = list(count.values())

    plt.figure(figsize=(8, 5))

    plt.bar(labels, values)

    plt.title("Patient Activity Analytics")

    plt.xlabel("Activities")

    plt.ylabel("Count")

    plt.savefig("static/chart.png")

    return render_template(
        "analytics.html",
        logs=patient_events
    )

# =========================================
# AI CHATBOT
# =========================================

# =========================================
# AI CHATBOT
# =========================================

@app.route("/chat", methods=["GET", "POST"])
def chat():

    answer = ""

    if request.method == "POST":

        question = request.form[
            "question"
        ].lower()

        sleep_count = 0
        fall_count = 0
        smile_count = 0
        sit_count = 0
        stand_count = 0
        high_risk = 0

        all_activities = []

        for e in patient_events:

            activity = e["activity"]
            emotion = e["emotion"]
            risk = e["risk"]

            all_activities.append(activity)

            if "Sleeping" in activity:
                sleep_count += 1

            if "Fall" in activity:
                fall_count += 1

            if "Sitting" in activity:
                sit_count += 1

            if "Standing" in activity:
                stand_count += 1

            if "Happy" in emotion:
                smile_count += 1

            if risk == "High":
                high_risk += 1

        intents = {

            "sleep": {
                "questions": [
                    "how long sleeping",
                    "was patient sleeping",
                    "sleeping korchilo",
                    "ghumachilo kina",
                    "patient resting"
                ],
                "answer": (
                    f"Patient was sleeping/resting "
                    f"for around {sleep_count} monitored moments."
                )
            },

            "fall": {
                "questions": [
                    "did patient fall",
                    "fall detected",
                    "pore gechilo kina",
                    "dangerous activity"
                ],
                "answer": (
                    "Possible fall activity detected."
                    if fall_count > 0 else
                    "No fall activity detected."
                )
            },

            "smile": {
                "questions": [
                    "was patient smiling",
                    "happy chilo",
                    "smilling korchilo",
                    "patient happy"
                ],
                "answer": (
                    "Patient appeared happy/smiling during monitoring."
                    if smile_count > 0 else
                    "No smiling activity detected."
                )
            },

            "sitting": {
                "questions": [
                    "patient sitting",
                    "boshechilo",
                    "sitting activity"
                ],
                "answer": (
                    f"Sitting activity detected "
                    f"{sit_count} times."
                )
            },

            "standing": {
                "questions": [
                    "standing activity",
                    "dariye chilo",
                    "patient standing"
                ],
                "answer": (
                    f"Standing activity detected "
                    f"{stand_count} times."
                )
            },

            "risk": {
                "questions": [
                    "high risk",
                    "risk analysis",
                    "patient safe kina"
                ],
                "answer": (
                    f"High risk events detected: "
                    f"{high_risk}."
                )
            },

            "activities": {
                "questions": [
                    "activities detected",
                    "what happened",
                    "monitoring summary"
                ],
                "answer": (
                    "Detected activities: " +
                    ", ".join(
                        list(set(all_activities))
                    )
                )
            }
        }

        best_score = 0

        best_answer = (
            "Sorry, I could not understand the question clearly."
        )

        question_embedding = nlp_model.encode(
            [question]
        )

        for intent in intents.values():

            for sample_q in intent[
                "questions"
            ]:

                sample_embedding = nlp_model.encode(
                    [sample_q]
                )

                score = cosine_similarity(
                    question_embedding,
                    sample_embedding
                )[0][0]

                if score > best_score:

                    best_score = score
                    best_answer = intent[
                        "answer"
                    ]

        answer = best_answer

    return render_template(
        "chat.html",
        answer=answer
    )
def chat():

    answer = ""

    if request.method == "POST":

        question = request.form["question"].lower()

        # Sleeping
        if "sleep" in question:

            sleep_events = [
                e for e in patient_events
                if "Sleeping" in e["activity"]
            ]

            duration = len(sleep_events)

            answer = (
                f"Patient was sleeping/resting "
                f"for approximately {duration} moments."
            )

        # Fall
        elif "fall" in question:

            fall_events = [
                e for e in patient_events
                if "Fall" in e["activity"]
            ]

            if len(fall_events) > 0:

                answer = (
                    "Yes. Possible fall activity "
                    "was detected."
                )

            else:

                answer = (
                    "No fall activity was detected."
                )

        # Smile
        elif "smile" in question or "happy" in question:

            smile_events = [
                e for e in patient_events
                if "Happy" in e["emotion"]
            ]

            if len(smile_events) > 0:

                answer = (
                    "Patient appeared happy/smiling "
                    "during monitoring."
                )

            else:

                answer = (
                    "No smiling activity detected."
                )

        # Sitting
        elif "sit" in question:

            sit_events = [
                e for e in patient_events
                if "Sitting" in e["activity"]
            ]

            answer = (
                f"Sitting activity detected "
                f"{len(sit_events)} times."
            )

        # Standing
        elif "stand" in question:

            stand_events = [
                e for e in patient_events
                if "Standing" in e["activity"]
            ]

            answer = (
                f"Standing activity detected "
                f"{len(stand_events)} times."
            )

        # Risk
        elif "risk" in question:

            high_risk = [
                e for e in patient_events
                if e["risk"] == "High"
            ]

            answer = (
                f"High risk events detected: "
                f"{len(high_risk)}"
            )

        # Activities
        elif "activity" in question:

            activities = []

            for e in patient_events:

                activities.append(
                    e["activity"]
                )

            unique_activities = list(
                set(activities)
            )

            answer = (
                "Detected activities: "
                + ", ".join(unique_activities)
            )

        else:

            answer = (
                "Question not recognized. "
                "Try asking about sleeping, "
                "fall, smiling, sitting, "
                "standing, risk or activities."
            )

    return render_template(
        "chat.html",
        answer=answer
    )
# =========================================
# PROCESSED IMAGE
# =========================================

@app.route("/processed/<filename>")
def processed_file(filename):

    return send_from_directory(
        app.config["PROCESSED_FOLDER"],
        filename
    )

# =========================================
# RUN APP
# =========================================

if __name__ == "__main__":

    app.run(debug=False)
