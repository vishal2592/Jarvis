from flask import Flask, request, jsonify, render_template
import os
from backend.main import speak, command, social_media, schedule, openApp, closeApp, browsing, condition, find_university_location
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import json
import pickle

app = Flask(__name__, template_folder='frontend', static_folder='static')

# Load the NLP components from the backend folder
backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend')

with open(os.path.join(backend_dir, "intents.json")) as file:
    data = json.load(file)

with open(os.path.join(backend_dir, "tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)

with open(os.path.join(backend_dir, "label_encoder.pkl"), "rb") as encoder_file:
    label_encoder = pickle.load(encoder_file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_command():
    data = request.get_json()
    user_input = data['message'].lower()
    response = ""

    try:
        if ('facebook' in user_input) or ('discord' in user_input) or ('whatsapp' in user_input) or ('instagram' in user_input):
            social_media(user_input)
            response = f"Opening {user_input.split(' ')[1]} for you."
        elif ("university time table" in user_input) or ("schedule" in user_input):
            schedule_response = schedule()
            response = schedule_response if schedule_response else "Here's your schedule for today."
        elif ("where is the university" in user_input) or ("university location" in user_input):
            location_response = find_university_location(user_input)
            response = location_response if location_response else "The university is located in Rajkot, India."
        elif ("volume up" in user_input) or ("increase volume" in user_input):
            pyautogui.press("volumeup")
            response = "Volume increased"
        elif ("volume down" in user_input) or ("decrease volume" in user_input):
            pyautogui.press("volumedown")
            response = "Volume decreased"
        elif ("volume mute" in user_input) or ("mute the sound" in user_input):
            pyautogui.press("volumemute")
            response = "Volume muted"
        elif ("open calculator" in user_input) or ("open notepad" in user_input) or ("open paint" in user_input):
            openApp(user_input)
            response = f"Opening {user_input.split(' ')[1]} for you."
        elif ("close calculator" in user_input) or ("close notepad" in user_input) or ("close paint" in user_input):
            closeApp(user_input)
            response = f"Closing {user_input.split(' ')[1]}."
        elif ("open google" in user_input) or ("open edge" in user_input):
            browsing(user_input)
            response = "Opening browser for you."
        elif ("system condition" in user_input) or ("condition of the system" in user_input):
            condition_response = condition()
            response = condition_response if condition_response else "Here's your system condition."
        else:
            # Use the NLP model for other queries
            padded_sequences = pad_sequences(tokenizer.texts_to_sequences([user_input]), maxlen=20, truncating='post')
            result = model.predict(padded_sequences)
            tag = label_encoder.inverse_transform([np.argmax(result)])

            for i in data['intents']:
                if i['tag'] == tag:
                    response = np.random.choice(i['responses'])
                    break
        
        speak(response)
        return jsonify({'response': response})
    
    except Exception as e:
        print(f"Error processing command: {e}", file=sys.stderr)
        return jsonify({'response': "Sorry, I encountered an error processing your request."})

if __name__ == '__main__':
    app.run(debug=True)