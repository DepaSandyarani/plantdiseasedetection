import os
import sqlite3
import numpy as np
from flask import Flask, render_template, request, redirect, session, flash
from flask_bcrypt import Bcrypt
from werkzeug.utils import secure_filename
from keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
app.secret_key = "supersecretkey"
bcrypt = Bcrypt(app)

# ===============================
# MODEL CONFIG
# ===============================

MODEL_PATH = "tomato_disease_model.keras"
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = None

def get_model():
    global model
    if model is None:
        print("Loading model...")
        model = load_model(MODEL_PATH)
        print("Model loaded successfully")
    return model


# ===============================
# CLASS NAMES (MUST MATCH TRAINING)
# ===============================

class_names = [
"Tomato___Bacterial_spot",
"Tomato___Early_blight",
"Tomato___Late_blight",
"Tomato___Leaf_Mold",
"Tomato___Septoria_leaf_spot",
"Tomato___Spider_mites Two-spotted_spider_mite",
"Tomato___Target_Spot",
"Tomato___Tomato_Yellow_Leaf_Curl_Virus",
"Tomato___Tomato_mosaic_virus",
"Tomato___healthy"
]


# ===============================
# PESTICIDE MAP
# ===============================

pesticide_map = {
"Tomato___Bacterial_spot":{"name":"Copper Oxychloride 50% WP","image":"pesticides/copper_oxychloride.jpg","buy_url":"https://www.amazon.in/s?k=Copper+Oxychloride+50%25+WP+fungicide"},
"Tomato___Early_blight":{"name":"Mancozeb 75% WP","image":"pesticides/mancozeb.jpg","buy_url":"https://www.amazon.in/s?k=Mancozeb+75%25+WP+fungicide"},
"Tomato___Late_blight":{"name":"Metalaxyl + Mancozeb (Ridomil Gold)","image":"pesticides/ridomil_gold.jpg","buy_url":"https://www.amazon.in/s?k=Ridomil+Gold+Metalaxyl+Mancozeb"},
"Tomato___Leaf_Mold":{"name":"Chlorothalonil 75% WP","image":"pesticides/chlorothalonil.jpg","buy_url":"https://www.amazon.in/s?k=Chlorothalonil+75%25+WP"},
"Tomato___Septoria_leaf_spot":{"name":"Mancozeb 75% WP","image":"pesticides/mancozeb.jpg","buy_url":"https://www.amazon.in/s?k=Mancozeb+fungicide"},
"Tomato___Spider_mites Two-spotted_spider_mite":{"name":"Abamectin 1.9% EC","image":"pesticides/abamectin.jpg","buy_url":"https://www.amazon.in/s?k=Abamectin+1.9%25+EC"},
"Tomato___Target_Spot":{"name":"Azoxystrobin 23% SC","image":"pesticides/azoxystrobin.jpg","buy_url":"https://www.amazon.in/s?k=Azoxystrobin+23%25+SC"},
"Tomato___Tomato_Yellow_Leaf_Curl_Virus":{"name":"Imidacloprid 17.8% SL","image":"pesticides/imidacloprid.jpg","buy_url":"https://www.amazon.in/s?k=Imidacloprid+17.8%25+SL"},
"Tomato___Tomato_mosaic_virus":{"name":"Thiamethoxam 25% WG","image":"pesticides/thiamethoxam.jpg","buy_url":"https://www.amazon.in/s?k=Thiamethoxam+25%25+WG"},
"Tomato___healthy":{"name":"Neem Oil (Preventive)","image":"pesticides/neem_oil.jpg","buy_url":"https://www.amazon.in/s?k=Neem+Oil+for+plants"}
}


# ===============================
# DISEASE INFO
# ===============================

disease_info = {

"Tomato___Bacterial_spot": {
"description": "Bacterial spot causes dark brown spots on leaves and fruits.",
"prevention": "Avoid overhead irrigation and apply copper-based fungicides."
},

"Tomato___Early_blight": {
"description": "Early blight causes concentric ring spots on lower leaves.",
"prevention": "Remove infected leaves and apply Mancozeb fungicide."
},

"Tomato___Late_blight": {
"description": "Late blight causes large dark patches on leaves and fruits.",
"prevention": "Ensure proper air circulation and apply Metalaxyl + Mancozeb."
},

"Tomato___Leaf_Mold": {
"description": "Leaf mold creates yellow patches on upper leaf surface.",
"prevention": "Improve ventilation and apply Chlorothalonil."
},

"Tomato___Septoria_leaf_spot": {
"description": "Small circular spots with dark borders appear on leaves.",
"prevention": "Remove affected leaves and apply fungicide regularly."
},

"Tomato___Spider_mites Two-spotted_spider_mite": {
"description": "Tiny spider mites cause yellow speckles and webbing.",
"prevention": "Spray Abamectin and maintain proper humidity."
},

"Tomato___Target_Spot": {
"description": "Target spot creates dark concentric lesions.",
"prevention": "Apply Azoxystrobin and avoid excess leaf wetness."
},

"Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
"description": "Leaves curl upward and turn yellow due to viral infection.",
"prevention": "Control whiteflies using Imidacloprid."
},

"Tomato___Tomato_mosaic_virus": {
"description": "Mosaic virus causes mottled light and dark green patches.",
"prevention": "Remove infected plants and disinfect tools."
},

"Tomato___healthy": {
"description": "The plant appears healthy with no visible disease.",
"prevention": "Maintain proper watering and balanced nutrition."
}
}


# ===============================
# PREDICTION FUNCTION
# ===============================

def predict_image(img_path):
    model = get_model()

    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)

    disease_name = class_names[predicted_index].strip()

    return disease_name


# ===============================
# ROUTES
# ===============================

@app.route("/")
def home():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("index.html", username=session["username"])


@app.route("/login", methods=["GET","POST"])
def login():
    if "user_id" in session:
        return redirect("/")

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=?", (username,))
        user = c.fetchone()
        conn.close()

        if user and bcrypt.check_password_hash(user[2], password):
            session["user_id"] = user[0]
            session["username"] = user[1]
            return redirect("/")
        else:
            flash("Invalid Credentials")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/submit", methods=["POST"])
def submit():
    if "user_id" not in session:
        return redirect("/login")

    file = request.files["image"]
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    # FIXED LINE
    disease_name= predict_image(file_path)

    print("Predicted:", disease_name)

    info = disease_info.get(disease_name, {})
    pesticide = pesticide_map.get(disease_name, {})

    description = info.get("description", "Information not available.")
    prevention = info.get("prevention", "No prevention steps available.")
    pesticide_name = pesticide.get("name", "Not available")
    pesticide_image = pesticide.get("image", "")
    buy_url = pesticide.get("buy_url", "#")

    return render_template("result.html",
                           disease=disease_name,
                           description=description,
                           prevention=prevention,
                           pesticide_name=pesticide_name,
                           pesticide_image=pesticide_image,
                           buy_url=buy_url,
                           uploaded_image=file_path)


if __name__ == "__main__":
    get_model()
    app.run(debug=True)