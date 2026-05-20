from flask import Flask, render_template, request, redirect, url_for, session, flash
import pickle
import numpy as np
from functools import wraps

app = Flask(__name__)
app.secret_key = "secret123"   # required for session

# 🔹 Dummy user (you can later connect DB)
USER = {
    "email": "admin@approveai.com",
    "password": "1234"
}

# 🔹 Load Model & Scaler
model = pickle.load(open('Loan_Approval_New_Model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# 🔐 LOGIN REQUIRED DECORATOR
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function


# 🔹 LOGIN PAGE (Default Entry)
@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        if email == USER["email"] and password == USER["password"]:
            session["user"] = email
            return redirect(url_for('home'))
        else:
            flash("Invalid Email or Password")

    return render_template('login.html')


# 🔹 HOME PAGE (Protected)
@app.route('/home')
@login_required
def home():
    return render_template('home.html')


# 🔹 ABOUT PAGE (Protected)
@app.route('/about')
@login_required
def about():
    return render_template('about.html')


# 🔹 SERVICES PAGE (Protected)
@app.route('/services')
@login_required
def services():
    return render_template('service.html')  

@app.route('/contact')
@login_required
def contact():
    return render_template('contact.html')


@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        # ✅ TAKE INPUT (MAKE SURE NAMES MATCH HTML EXACTLY)
        data = np.array([[
            float(request.form.get('no_of_dependents', 0)),
            float(request.form.get('education_enc', 0)),
            float(request.form.get('self_employed_enc', 0)),
            float(request.form.get('income_annum', 0)),
            float(request.form.get('loan_amount', 0)),
            float(request.form.get('Loan_Term', 0)),   # ⚠️ match HTML name
            float(request.form.get('cibil_score', 0)),
            float(request.form.get('Total_Assets_Value', 0))  # ⚠️ FIXED NAME
        ]])

        print("Input Data:", data)

        # ✅ APPLY SCALER
        data_scaled = scaler.transform(data)

        # ✅ PREDICT
        prediction = model.predict(data_scaled)
        prob = model.predict_proba(data_scaled)

        confidence = round(prob[0][1] * 100, 2)

        print("Prediction:", prediction)
        print("Confidence:", confidence)

        # ✅ RESULT
        if prediction[0] == 1:
            result = "Approved"
        else:
            result = "Rejected"

        # ✅ SEND TO RESULT PAGE
        return render_template(
            'result.html',
            result=result,
            confidence=confidence
        )

    except Exception as e:
        print("Error:", e)
        return render_template(
            'result.html',
            result="Error",
            confidence=0
        )

# 🔓 LOGOUT
@app.route('/logout')
@login_required
def logout():
    session.pop("user", None)
    return redirect(url_for('login'))


# 🔹 RUN APP
if __name__ == "__main__":
    app.run(debug=True)