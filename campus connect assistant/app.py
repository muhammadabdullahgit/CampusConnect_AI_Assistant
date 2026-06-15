import os
import cv2
import gradio as gr
import whisper
import requests
import tempfile
import numpy as np
import soundfile as sf
import sounddevice as sd
import speech_recognition as sr

from PIL import Image
from pydub import AudioSegment
from dotenv import load_dotenv
from openai import OpenAI

# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

# ============================================================
# OLLAMA CLIENT
# ============================================================

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

# ============================================================
# LOAD WHISPER
# ============================================================

print("Loading Whisper Model...")

whisper_model = whisper.load_model("base")

print("Whisper Ready!")

# ============================================================
# GLOBAL SESSION STORAGE
# ============================================================

conversation_history = []

intent_history = []

sentiment_history = []

activity_history = []

text_count = 0

voice_count = 0

image_count = 0

video_count = 0

webcam_count = 0

# ============================================================
# SCENARIOS
# ============================================================

SCENARIOS = {
    "Campus Connect Assistant":
    """
    You are a helpful university campus assistant.
    Help regarding:
    Admissions
    Fees
    Finance
    Courses
    Courses Registration
    Timetable
    Hostel
    Transport
    Scholarships
    Financial Aid
    Examination
    Grades
    Give concise answers.
    """
}

# ============================================================
# INTENT DATABASE
# ============================================================

INTENTS = {

    "ADMISSION": [
        "admission",
        "apply",
        "eligibility",
        "enroll"
    ],

    "FEE": [
        "fee",
        "fees",
        "payment",
        "challan",
        "refund"
    ],

    "COURSE": [
        "course",
        "subject",
        "credit",
        "semester"
    ],

    "HOSTEL": [
        "hostel",
        "room",
        "accommodation"
    ],

    "COMPLAINT": [
        "problem",
        "issue",
        "error",
        "broken",
        "fail"
    ],

    "SUPPORT": [
        "help",
        "support",
        "assist",
        "unable"
    ],

    "FOOD": [
        "pizza",
        "burger",
        "food",
        "menu",
        "order"
    ]
}

# ============================================================
# INTENT DETECTION
# ============================================================

def detect_intent(text):

    text = text.lower()

    best_intent = "GENERAL"

    best_score = 0

    for intent, keywords in INTENTS.items():

        score = 0

        for word in keywords:

            if word in text:
                score += 1

        if score > best_score:

            best_score = score

            best_intent = intent

    return best_intent

# ============================================================
# SIMPLE SENTIMENT DETECTION
# ============================================================

POSITIVE_WORDS = [

    "good",
    "great",
    "excellent",
    "amazing",
    "thanks",
    "thank you",
    "happy",
    "love"
]

NEGATIVE_WORDS = [

    "bad",
    "error",
    "issue",
    "problem",
    "fail",
    "broken",
    "angry",
    "refund"
]

def detect_sentiment(text):

    text = text.lower()

    positive = 0
    negative = 0

    for word in POSITIVE_WORDS:

        if word in text:
            positive += 1

    for word in NEGATIVE_WORDS:

        if word in text:
            negative += 1

    if positive > negative:
        return "Positive"

    if negative > positive:
        return "Negative"

    return "Neutral"


# ============================================================
# SAVE SESSION DATA
# ============================================================

def update_session(user_text,
                   intent,
                   sentiment,
                   activity):

    conversation_history.append(user_text)

    intent_history.append(intent)

    sentiment_history.append(sentiment)

    activity_history.append(activity)

# ============================================================
# OLLAMA QUERY
# ============================================================

def ask_llama(message,
              scenario):

    try:

        system_prompt = SCENARIOS.get(
            scenario,
            SCENARIOS["Campus Connect Assistant"]
        )

        response = client.chat.completions.create(

            model="llama3",

            messages=[

                {
                    "role": "system",
                    "content": system_prompt
                },

                {
                    "role": "user",
                    "content": message
                }
            ]
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"Error: {str(e)}"

# ============================================================
# TEXT PROCESSOR
# ============================================================

def process_text(user_text,
                 scenario):

    global text_count

    text_count += 1

    intent = detect_intent(user_text)

    sentiment = detect_sentiment(user_text)

    update_session(
        user_text,
        intent,
        sentiment,
        "Text"
    )

    response = ask_llama(
        user_text,
        scenario
    )

    return f"""
Intent:
{intent}

Sentiment:
{sentiment}


Response:
{response}
"""

# ============================================================
# AUDIO + IMAGE + VIDEO + WEBCAM
# ============================================================

# ============================================================
# SPEECH TO TEXT (WHISPER)
# ============================================================

def speech_to_text(audio_path):
    if audio_path is None:
        return "No audio provided"
    try:
        result = whisper_model.transcribe(
            audio_path
        )

        text = result["text"].strip()

        if text == "":
            return "No speech detected"

        return text

    except Exception as e:

        return f"Error: {str(e)}"

# ============================================================
# VOICE CHAT
# ============================================================

def voice_chat(audio_path,
               scenario):

    global voice_count

    voice_count += 1

    text = speech_to_text(audio_path)

    intent = detect_intent(text)

    sentiment = detect_sentiment(text)

    update_session(
        text,
        intent,
        sentiment,
        "Voice Upload"
    )

    response = ask_llama(
        text,
        scenario
    )

    return (

        text,

        f"""
Intent:
{intent}

Sentiment:
{sentiment}


Response:
{response}
"""
    )

# ============================================================
# LIVE MICROPHONE
# ============================================================

def record_microphone():

    recognizer = sr.Recognizer()

    try:

        with sr.Microphone() as source:

            recognizer.adjust_for_ambient_noise(
                source,
                duration=1
            )

            audio = recognizer.listen(
                source,
                timeout=10
            )

            temp_file = "live_mic.wav"

            with open(temp_file, "wb") as f:

                f.write(
                    audio.get_wav_data()
                )

            return temp_file

    except Exception as e:

        print(e)

        return None

# ============================================================
# LIVE MIC CHAT
# ============================================================

def live_microphone_chat(
        scenario):

    global voice_count

    voice_count += 1

    audio_file = record_microphone()

    if audio_file is None:

        return (
            "Microphone Error",
            ""
        )

    text = speech_to_text(
        audio_file
    )

    intent = detect_intent(text)

    sentiment = detect_sentiment(text)

    update_session(
        text,
        intent,
        sentiment,
        "Live Mic"
    )

    response = ask_llama(
        text,
        scenario
    )

    return (

        text,

        f"""
Intent:
{intent}

Sentiment:
{sentiment}


Response:
{response}
"""
    )

# ============================================================
# AUDIO INFORMATION
# ============================================================

def audio_ai_analysis(
        audio_path,
        scenario):

    if audio_path is None:
        return "No audio uploaded"

    text = speech_to_text(audio_path)

    intent = detect_intent(text)

    sentiment = detect_sentiment(text)

    response = ask_llama(

        f"""
Recognized Speech:

{text}

Intent:
{intent}

Sentiment:
{sentiment}

Generate a helpful response.
""",

        scenario
    )

    return f"""
Recognized Text:

{text}

-----------------------

Intent:
{intent}

Sentiment:
{sentiment}

-----------------------

AI Response:

{response}
"""

# ============================================================
# SAVE AUDIO COPY
# ============================================================

def save_audio_copy(audio_path):

    if audio_path is None:
        return "No Audio"

    try:

        data, sr = sf.read(
            audio_path
        )

        output = "audio_copy.wav"

        sf.write(
            output,
            data,
            sr
        )

        return f"Saved: {output}"

    except Exception as e:

        return str(e)

# ============================================================
# IMAGE PROCESSING
# ============================================================

def process_image(image):

    global image_count

    image_count += 1

    if image is None:
        return None

    img = np.array(image)

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    return edges

# ============================================================
# IMAGE INFORMATION
# ============================================================

def image_ai_analysis(
        image,
        scenario):

    if image is None:
        return "No image uploaded"

    img = np.array(image)

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    brightness = np.mean(gray)

    if brightness > 170:

        lighting = "Bright"

    elif brightness > 90:

        lighting = "Normal"

    else:

        lighting = "Dark"

    prompt = f"""
User uploaded an image.

Lighting:
{lighting}

Brightness:
{brightness:.2f}

Based on the image characteristics provide:

1. Possible emotion
2. Possible gesture
3. Possible activity
4. Possible scene description
5. Recommendation

Keep answer concise.
"""

    return ask_llama(
        prompt,
        scenario
    )

# ============================================================
# IMAGE QUESTION
# ============================================================

def image_question(
        image,
        question,
        scenario):

    global image_count

    image_count += 1

    if image is None:

        return "Upload image first"

    info = "Image uploaded successfully."

    prompt = f"""
Image Information:

{info}

User Question:

{question}

Answer the question.
"""

    return ask_llama(
        prompt,
        scenario
    )

# ============================================================
# WEBCAM ANALYSIS
# ============================================================

def webcam_analysis(
        image,
        scenario):

    global webcam_count

    webcam_count += 1

    if image is None:
        return "No Webcam Image"

    img = np.array(image)

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    brightness = np.mean(gray)

    prompt = f"""
User captured a webcam image.

Brightness:
{brightness:.2f}

Analyze:

1. Possible facial expression
2. Possible emotion
3. User engagement level
4. Recommendation

Keep answer concise.
"""

    return ask_llama(
        prompt,
        scenario
    )

# ============================================================
# VIDEO ANALYSIS
# ============================================================

def analyze_video(
        video_path,
        scenario):

    global video_count

    video_count += 1

    if video_path is None:
        return "No Video"

    try:

        cap = cv2.VideoCapture(
            video_path
        )

        frames = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        duration = 0

        if fps > 0:
            duration = frames / fps

        ret, frame = cap.read()

        brightness = 0

        if ret:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            brightness = np.mean(
                gray
            )

        cap.release()

        prompt = f"""
Video Uploaded

Frames:
{frames}

Duration:
{duration:.2f} seconds

Brightness:
{brightness:.2f}

Provide:

1. Possible activity
2. Motion level
3. User engagement
4. Scene summary
5. Recommendation

Keep answer concise.
"""

        return ask_llama(
            prompt,
            scenario
        )

    except Exception as e:

        return str(e)

# ============================================================
# SYSTEM TEST
# ============================================================

def network_test():

    try:

        response = requests.get(

            "http://localhost:11434/api/tags",

            timeout=5
        )

        return response.text

    except Exception as e:

        return str(e)

# ============================================================
# REPORTS + DASHBOARD + GRADIO UI
# ============================================================

# ============================================================
# SESSION REPORT
# ============================================================

def generate_report():

    unique_intents = []

    for i in intent_history:

        if i not in unique_intents:

            unique_intents.append(i)

    positive = sentiment_history.count(
        "Positive"
    )

    negative = sentiment_history.count(
        "Negative"
    )

    neutral = sentiment_history.count(
        "Neutral"
    )

    return f"""
BSSE23100(A) AI ASSISTANT

===============================

Total Interactions:
{len(conversation_history)}

Text Queries:
{text_count}

Voice Queries:
{voice_count}

Image Activities:
{image_count}

Video Activities:
{video_count}

Webcam Activities:
{webcam_count}

===============================

Unique Intents:

{unique_intents}

===============================

Positive:
{positive}

Negative:
{negative}

Neutral:
{neutral}

===============================

Activity History:

{activity_history}

===============================

Conversation Count:
{len(conversation_history)}
"""
# ============================================================
# DASHBOARD
# ============================================================

def dashboard():

    return f"""
LIVE DASHBOARD

Text:
{text_count}

Voice:
{voice_count}

Images:
{image_count}

Videos:
{video_count}

Webcam:
{webcam_count}

Total:
{len(conversation_history)}
"""

# ============================================================
# CLEAR SESSION
# ============================================================

def clear_session():

    global conversation_history
    global intent_history
    global sentiment_history
    global activity_history

    global text_count
    global voice_count
    global image_count
    global video_count
    global webcam_count

    conversation_history.clear()

    intent_history.clear()

    sentiment_history.clear()

    activity_history.clear()

    text_count = 0

    voice_count = 0

    image_count = 0

    video_count = 0

    webcam_count = 0

    return "Session Cleared"

# ============================================================
# GRADIO UI
# ============================================================

with gr.Blocks(
    title="BSSE 23100 Campus connect Assistant",
    theme=gr.themes.Soft(),
    fill_height=True,
    css="""
    .gr-block,
    .gr-box,
    footer {
        display: none !important;
    }
    .gradio-container {
        max-width: 100% !important;
        margin: auto;
    }
    .block {
        background: rgba(255,255,255,0.95) !important;

    border: 1px solid #d9d9d9 !important;

    border-radius: 16px !important;

    box-shadow:
        0 8px 24px rgba(0,0,0,.08);

    padding: 15px !important;
    }
    button {
        border-radius: 10px !important;
    }
    """
) as demo:
    gr.Markdown("""# CampusConnect""")
    scenario = scenario = gr.State(
    value="Campus Connect Assistant"
    )

    # ====================================================
    # TEXT CHAT
    # ====================================================

    with gr.Tab("Text Chat"):

        txt = gr.Textbox(
            label="Enter Query"
        )

        txt_output = gr.Textbox(
            lines=7,
            label="Assistant Response"
        )

        txt_btn = gr.Button(
            "Send"
        )

        txt_btn.click(
            process_text,
            inputs=[
                txt,
                scenario
            ],
            outputs=txt_output
        )

    # ====================================================
    # VOICE CHAT
    # ====================================================

    with gr.Tab("Voice Upload"):

        audio_input = gr.Audio(

            sources=["microphone"],

            type="filepath"
        )

        transcript = gr.Textbox(
            label="Transcript"
        )

        response_box = gr.Textbox(
            lines=7,
            label="Response"
        )

        voice_btn = gr.Button(
            "Process Voice"
        )

        voice_btn.click(

            voice_chat,

            inputs=[
                audio_input,
                scenario
            ],

            outputs=[
                transcript,
                response_box
            ]
        )

    # ====================================================
    # LIVE MICROPHONE
    # ====================================================

    with gr.Tab("Live Microphone"):

        live_text = gr.Textbox(
            label="Recognized Text"
        )

        live_response = gr.Textbox(
            lines=7,
            label="Assistant Response"
        )

        live_btn = gr.Button(
            "Record From PC Microphone"
        )

        live_btn.click(

            live_microphone_chat,

            inputs=scenario,

            outputs=[
                live_text,
                live_response
            ]
        )

    # ====================================================
    # IMAGE PROCESSING
    # ====================================================

    with gr.Tab("Image Analysis"):

        image_input = gr.Image(
            type="pil"
        )

        processed_image = gr.Image()

        image_ai_output = gr.Textbox(
            lines=7,
            label="AI Image Analysis"
        )

        image_question_box = gr.Textbox(
            label="Question About Image"
        )

        image_answer = gr.Textbox(
            lines=7
        )

        process_btn = gr.Button(
            "Process Image"
        )

        ask_btn = gr.Button(
            "Ask About Image"
        )

        process_btn.click(

            process_image,

            inputs=image_input,

            outputs=processed_image
        )

        process_btn.click(

            image_ai_analysis,

            inputs=[
                image_input,
                scenario
            ],

            outputs=image_ai_output
        )

        ask_btn.click(

            image_question,

            inputs=[
                image_input,
                image_question_box,
                scenario
            ],

            outputs=image_answer
        )

    # ====================================================
    # WEBCAM
    # ====================================================

    with gr.Tab("Webcam Analysis"):

        webcam = gr.Image(

            sources=["webcam"],

            type="pil"
        )

        webcam_output = gr.Textbox()

        webcam_btn = gr.Button(
            "Analyze Webcam"
        )

        webcam_btn.click(

            webcam_analysis,

            inputs=[
                webcam,
                scenario
            ],

            outputs=webcam_output
        )

    # ====================================================
    # VIDEO
    # ====================================================

    with gr.Tab("Video Analysis"):

        video = gr.Video()

        video_output = gr.Textbox()

        video_btn = gr.Button(
            "Analyze Video"
        )

        video_btn.click(

            analyze_video,

            inputs=[
                video,
                scenario
            ],

            outputs=video_output
        )

    # ====================================================
    # AUDIO TOOLS
    # ====================================================

    with gr.Tab("Audio Assistant"):

        audio_tool = gr.Audio(
            type="filepath"
        )

        audio_result = gr.Textbox(
            lines=10
        )

        audio_btn = gr.Button(
            "Analyze Audio"
        )

        audio_btn.click(

            audio_ai_analysis,

            inputs=[
                audio_tool,
                scenario
            ],

            outputs=audio_result
        )

    # ====================================================
    # REPORT
    # ====================================================

    with gr.Tab("Session Report"):

        report_box = gr.Textbox(
            lines=10
        )

        report_btn = gr.Button(
            "Generate Report"
        )

        report_btn.click(
            generate_report,
            outputs=report_box
        )

    # ====================================================
    # DASHBOARD
    # ====================================================

    with gr.Tab("Dashboard"):

        dash_box = gr.Textbox(
            lines=10
        )

        dash_btn = gr.Button(
            "Refresh Dashboard"
        )

        dash_btn.click(
            dashboard,
            outputs=dash_box
        )

    # ====================================================
    # SYSTEM TEST
    # ====================================================

    with gr.Tab("System Test"):

        system_output = gr.Textbox(
            lines=10
        )

        test_btn = gr.Button(
            "Test Ollama"
        )

        test_btn.click(
            network_test,
            outputs=system_output
        )

    # ====================================================
    # CLEAR
    # ====================================================

    with gr.Tab("Reset Session"):

        clear_output = gr.Textbox()

        clear_btn = gr.Button(
            "Clear Everything"
        )

        clear_btn.click(
            clear_session,
            outputs=clear_output
        )

# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
