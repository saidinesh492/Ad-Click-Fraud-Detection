import os
import pandas as pd
import numpy as np
import joblib
import pickle
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from database import db, User, PredictionLog
from datetime import datetime
import tensorflow as tf

app = Flask(__name__)
app.config['SECRET_KEY'] = 'ad_click_shield_secret_key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ad_click_shield.db'
app.config['UPLOAD_FOLDER'] = 'data'

db.init_app(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Create database tables
with app.app_context():
    db.create_all()

# Helper: Load model and scaler
def get_prediction_model():
    try:
        # We need the scaler and the meta-learner
        scaler = joblib.load('models/scaler.pkl')
        meta_learner = joblib.load('models/stacking_meta.pkl')
        
        # We also need the base models to generate inputs for the meta-learner
        lr = joblib.load('models/logistic_regression_model.pkl')
        rf = joblib.load('models/random_forest_model.pkl')
        xgb = joblib.load('models/xgboost_model.pkl')
        cnn = tf.keras.models.load_model('models/cnn_model.keras')
        lstm = tf.keras.models.load_model('models/lstm_model.keras')
        
        return {
            'scaler': scaler,
            'meta': meta_learner,
            'lr': lr,
            'rf': rf,
            'xgb': xgb,
            'cnn': cnn,
            'lstm': lstm
        }
    except Exception as e:
        print(f"Error loading models: {e}")
        return None

# ROUTES
@app.route('/')
def home():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and bcrypt.check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Login Unsuccessful. Please check username and password', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
        user = User(username=username, email=email, password=hashed_password)
        db.session.add(user)
        db.session.commit()
        flash('Your account has been created! You are now able to log in', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    recent_predictions = PredictionLog.query.filter_by(user_id=current_user.id).order_by(PredictionLog.timestamp.desc()).limit(10).all()
    return render_template('dashboard.html', predictions=recent_predictions)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    result = None
    confidence = None
    ip = app_id = device = os = channel = None
    if request.method == 'POST':
        ip = request.form.get('ip')
        app_id = request.form.get('app')
        device = request.form.get('device')
        os = request.form.get('os')
        channel = request.form.get('channel')
        
        # Prepare input features
        # Note: In real life we'd calculate hour, day, and ip_click_count 
        # from the request context or server time.
        now = datetime.now()
        hour = now.hour
        day = now.day
        # Placeholder for click count (needs real logic)
        ip_click_count = 1 
        
        features = np.array([[app_id, device, os, channel, hour, day, ip_click_count]], dtype=float)
        
        models = get_prediction_model()
        if models:
            # Scale
            features_scaled = models['scaler'].transform(features)
            
            # Get base predictions
            p1 = models['lr'].predict_proba(features_scaled)[:, 1]
            p2 = models['rf'].predict_proba(features_scaled)[:, 1]
            p3 = models['xgb'].predict_proba(features_scaled)[:, 1]
            
            # Reshape for DL
            features_dl = features_scaled.reshape(features_scaled.shape[0], features_scaled.shape[1], 1)
            p4 = models['cnn'].predict(features_dl).flatten()
            p5 = models['lstm'].predict(features_dl).flatten()
            
            # Combine for meta-learner
            stack_input = np.column_stack((p1, p2, p3, p4, p5))
            
            # Meta prediction
            prob = models['meta'].predict_proba(stack_input)[0, 1]
            
            # 1 = Genuine, 0 = Fraud
            if prob > 0.5:
                result = "GENUINE"
                confidence = prob * 100
            else:
                result = "FRAUD"
                confidence = (1 - prob) * 100
            
            # Save to log
            log = PredictionLog(
                user_id=current_user.id,
                ip=ip, app=app_id, device=device, os=os, channel=channel,
                result=result, confidence=confidence
            )
            db.session.add(log)
            db.session.commit()
        else:
            flash('Model not trained yet capsules. Please run training script first.', 'warning')

    return render_template('predict.html', result=result, confidence=confidence, 
                           ip=ip, app=app_id, device=device, os=os, channel=channel)

@app.route('/performance')
@login_required
def performance():
    metrics = {}
    if os.path.exists('models/metrics.pkl'):
        with open('models/metrics.pkl', 'rb') as f:
            metrics = pickle.load(f)
    return render_template('performance.html', metrics=metrics)

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file:
            filename = 'uploaded_data.csv'
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
            flash('File uploaded successfully! You can now trigger training (manual step for safety).', 'success')
    return render_template('upload.html')

if __name__ == '__main__':
    app.run(debug=True, port=5001)
