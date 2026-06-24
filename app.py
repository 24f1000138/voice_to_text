from flask import Flask, render_template, request, jsonify
from faster_whisper import WhisperModel
import tempfile
import os

app = Flask(__name__)

MODEL_NAME = "distil-large-v3"

print("Loading Whisper model...")
model = WhisperModel(
    MODEL_NAME,
    device="cpu",
    compute_type="int8"
)
print("Model loaded.\n")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/transcribe", methods=["POST"])
def transcribe_audio():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    audio = request.files["audio"]
    temp_file = tempfile.NamedTemporaryFile(
        suffix=".webm",
        delete=False
    )
    language = request.form.get("language")
    if language == "":
        language = None
    try:
        audio.save(temp_file.name)
        segments, info = model.transcribe(
            temp_file.name,
            language=language,
            beam_size=5,
            vad_filter=True
        )

        transcript = " ".join(
            segment.text.strip()
            for segment in segments
        )

        transcript = transcript.strip()
        return jsonify({
            "language": info.language,
            "transcript": transcript
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:

        temp_file.close()
        if os.path.exists(temp_file.name):
            os.remove(temp_file.name)


if __name__ == "__main__":
    app.run(debug=True)