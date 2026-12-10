from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import sys
import os
import psycopg
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_extractor import extract_features, calculate_entropy, is_base64_encoded, has_long_subdomain
import joblib
import numpy as np
import xgboost as xgb
from tensorflow import keras

app = Flask(__name__)
app.secret_key = 'dns-tunneling-detection-secret-key-2024'

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_URL = os.environ.get("DATABASE_URL")

MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "lstm_model.keras")
XGB_MODEL_PATH = os.path.join(MODELS_DIR, "xgboost_model.json")

DATA_DIR = os.path.join(BASE_DIR, "..", "data", "processed")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(DATA_DIR, "label_encoder.pkl")

# ---- Load scaler and label encoder ----
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

# ---- Load XGBoost model ----
xgb_model = xgb.XGBClassifier()
xgb_model.load_model(XGB_MODEL_PATH)

# ---- Load LSTM model (used for hybrid predictions) ----
lstm_model = keras.models.load_model(LSTM_MODEL_PATH)

# Hybrid model weights
ALPHA = 0.6
BETA = 0.4

# ---- Flask-Login Setup ----
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User class for Flask-Login
class User(UserMixin):
    def __init__(self, id, username, password):
        self.id = id
        self.username = username
        self.password = password

@login_manager.user_loader
def load_user(user_id):
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT id, username, password FROM users WHERE id = %s",
            (user_id,)
        ).fetchone()
    if row:
        return User(row[0], row[1], row[2])
    return None

# ---- Database Setup ----
def get_db_connection():
    if not DATABASE_URL:
        raise RuntimeError(
            "DATABASE_URL is not set. Configure it with your Render PostgreSQL connection URL."
        )
    return psycopg.connect(DATABASE_URL)


def init_db():
    with get_db_connection() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id BIGSERIAL PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        conn.execute('''
            CREATE TABLE IF NOT EXISTS detection_data (
                id BIGSERIAL PRIMARY KEY,
                username TEXT NOT NULL,
                dns_input TEXT NOT NULL,
                model_type TEXT NOT NULL,
                result TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        columns = conn.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema() AND table_name = 'detection_data'
            """
        ).fetchall()
        if any(column[0] == "user_id" for column in columns):
            conn.execute("ALTER TABLE detection_data ADD COLUMN IF NOT EXISTS username TEXT")
            conn.execute(
                """
                UPDATE detection_data AS detections
                SET username = users.username
                FROM users
                WHERE detections.user_id = users.id AND detections.username IS NULL
                """
            )
            conn.execute(
                "ALTER TABLE detection_data DROP CONSTRAINT IF EXISTS detection_data_user_id_fkey"
            )
            conn.execute("ALTER TABLE detection_data DROP COLUMN user_id")
            conn.execute("ALTER TABLE detection_data ALTER COLUMN username SET NOT NULL")

# Initialize database on startup
init_db()

# ---- Helper Functions ----
def validate_username(username):
    """Validate username: minimum 6 characters"""
    if len(username) < 6:
        return False, "Username must be at least 6 characters long."
    return True, ""

def validate_password(password):
    """Validate password: exactly 6 characters"""
    if len(password) != 6:
        return False, "Password must be exactly 6 characters long."
    return True, ""


def save_detection_data(username, dns_input, model_type, result):
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO detection_data (username, dns_input, model_type, result)
            VALUES (%s, %s, %s, %s)
            """,
            (username, dns_input, model_type, result)
        )


def apply_dns_heuristics(dns_input):
    """Apply comprehensive heuristics for DNS attack detection"""
    
    # 1. Check for high entropy (random/encoded domains) - Infiltration
    entropy = calculate_entropy(dns_input)
    if entropy > 4.0:
        return "Infiltration"
    
    # 2. Check for base64 encoding patterns - Infiltration
    if is_base64_encoded(dns_input):
        return "Infiltration"
    
    # 3. Check for long subdomains - Infiltration
    if has_long_subdomain(dns_input):
        return "Infiltration"
    
    # 4. Brute force / login attack patterns FIRST (more common)
    brute_patterns = [
        r'login', r'signin', r'auth', r'verify', r'password', r'reset',
        r'credential', r'session', r'token', r'access', r'oauth', 
        r'sso', r'mfa', r'2fa', r'admin', r'portal'
    ]
    matches = sum(1 for p in brute_patterns if p in dns_input.lower())
    if matches >= 2:
        return "Web Attack - Brute Force"
    
    # 5. SQL Injection patterns - Web Attack - Sql Injection
    sql_patterns = [
        r'sql', r'select', r'from', r'where', r'union', r'drop', r'insert', 
        r'update', r'delete', r'create', r'alter', r'exec', r'execute',
        r'\-\-', r';', r'\'or\'', r'1=1', r'or 1=1'
    ]
    for pattern in sql_patterns:
        if pattern in dns_input.lower():
            return "Web Attack - Sql Injection"
    
    # 6. XSS patterns - Web Attack - XSS
    xss_patterns = [
        'script', 'alert', 'javascript', 'onerror', 'onload',
        'onmouseover', '<img', '<iframe', '<embed', '<object>',
        'document', 'window'
    ]
    for pattern in xss_patterns:
        if pattern in dns_input.lower():
            return "Web Attack - XSS"
    
    # 7. Bot / C&C patterns
    bot_patterns = [
        r'botnet', r'bot', r'c&c', r'c2', r'zombie', r'mirai',
        r'command', r'control', r'infect', r'backdoor'
    ]
    for pattern in bot_patterns:
        if pattern in dns_input.lower():
            return "Bot"
    
    # 8. Port scan patterns
    portscan_patterns = [
        r'portscan', r'scan', r'nmap', r'recon', r'vulnerability',
        r'probe', r'sweep', r'enumerate'
    ]
    for pattern in portscan_patterns:
        if pattern in dns_input.lower():
            return "PortScan"
    
    # 9. DDoS patterns
    ddos_patterns = [
        r'ddos', r'dos', r'booter', r'stresser', r'amplification',
        r'flood', r'syn flood', r'udp flood', r'layer7'
    ]
    for pattern in ddos_patterns:
        if pattern in dns_input.lower():
            return "DDoS"
    
    # 10. DoS patterns
    dos_patterns = [
        r'slowloris', r'slowhttptest', r'goldeneye', r'hulk',
        r'resource exhaust', r'connection flood'
    ]
    for pattern in dos_patterns:
        if pattern in dns_input.lower():
            return "DoS"
    
    # 11. Brute force / patator patterns
    patator_patterns = [
        r'bruteforce', r'brute', r'patator', r'spray', r'stuffing',
        r'cracker', r'crack'
    ]
    for pattern in patator_patterns:
        if pattern in dns_input.lower():
            return "FTP-Patator"
    
    # 12. SSH bruteforce
    ssh_patterns = [
        r'ssh', r'ftp', r'telnet', r'rdp'
    ]
    for pattern in ssh_patterns:
        if pattern in dns_input.lower():
            return "SSH-Patator"
    
    # 13. DNS Tunneling / Exfiltration
    tunnel_patterns = [
        r'tunnel', r'exfil', r'dns', r'datatransfer', r'encoded',
        r'payload', r'malicious', r'attack'
    ]
    matches = sum(1 for p in tunnel_patterns if p in dns_input.lower())
    if matches >= 2:
        return "Infiltration"
    
    # 14. Random strings with high digit ratio (potential automated attack)
    digit_ratio = sum(c.isdigit() for c in dns_input) / max(len(dns_input), 1)
    if digit_ratio > 0.4:
        return "Infiltration"
    
    return "Benign"


# Normalize model label names to fixed values
LABEL_FIX_MAP = {
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � Sql Injection": "Web Attack - Sql Injection",
    "Web Attack � XSS": "Web Attack - XSS"
}

def normalize_label(label):
    return LABEL_FIX_MAP.get(label, label)


# ---- Authentication Routes ----

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        
        # Validate username (minimum 6 characters)
        valid, error = validate_username(username)
        if not valid:
            return render_template('register.html', error=error)
        
        # Validate password (exactly 6 characters)
        valid, error = validate_password(password)
        if not valid:
            return render_template('register.html', error=error)
        
        # Check if passwords match
        if password != confirm_password:
            return render_template('register.html', error="Passwords do not match.")
        
        # Hash the password
        hashed_password = generate_password_hash(password)
        
        # Store user in database
        try:
            with get_db_connection() as conn:
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (%s, %s)",
                    (username, hashed_password)
                )
            return render_template('login.html', success="Registration successful! Please login.")
        except psycopg.errors.UniqueViolation:
            return render_template('register.html', error="Username already exists.")
    
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        # Validate inputs
        if not username or not password:
            return render_template('login.html', error="Please enter both username and password.")
        
        # Check user in database
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT id, username, password FROM users WHERE username = %s",
                (username,)
            ).fetchone()
        
        if row and check_password_hash(row[2], password):
            user = User(row[0], row[1], row[2])
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error="Invalid username or password.")
    
    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


# ---- Home Route ----
@app.route('/')
def landing():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template('landing.html')

@app.route('/dashboard')
@login_required
def dashboard():
    # Ensure images directory exists
    images_dir = os.path.join(BASE_DIR, "static", "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # Generate comparison graph if not exists
    graph_path = os.path.join(images_dir, "model_comparison.png")
    if not os.path.exists(graph_path):
        generate_comparison_graph(graph_path)
    
    return render_template('home.html')


def generate_comparison_graph(save_path):
    """Generate model comparison bar chart"""
    models = ["DNN", "LSTM", "XGBoost", "Hybrid"]
    accuracies = [0.6079, 0.9868, 0.9949, 0.9952]  # From model_comparision.py
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=['blue', 'green', 'red', 'purple'])
    
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison for DNS Tunneling Detection")
    plt.ylim(0, 1.05)
    
    # Add accuracy values on top
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                 f"{height:.4f}", ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ---- Main DNS Detection Route ----

@app.route("/detection", methods=["GET", "POST"])
@login_required
def detection():
    prediction = ""
    model_choice = "xgboost"
    error_message = ""
    dns_input = ""
    
    if request.method == "POST":
        dns_input = request.form.get("dns_input", "").strip()
        model_choice = request.form.get("model_type", "xgboost")
        
        if not dns_input:
            error_message = "Please enter a DNS domain name."
        else:
            try:
                # First apply ML model
                features = extract_features(dns_input)
                
                if features is None:
                    error_message = "Error extracting features from DNS string."
                else:
                    features_scaled = scaler.transform(features)
                    
                    if model_choice == "xgboost":
                        pred_class = int(xgb_model.predict(features_scaled)[0])
                    elif model_choice == "hybrid":
                        xgb_probs = xgb_model.predict_proba(features_scaled)
                        features_lstm = features_scaled.reshape((features_scaled.shape[0], 1, features_scaled.shape[1]))
                        lstm_probs = lstm_model.predict(features_lstm, verbose=0)
                        hybrid_probs = (ALPHA * xgb_probs) + (BETA * lstm_probs)
                        pred_class = int(np.argmax(hybrid_probs, axis=1)[0])
                    else:
                        pred_class = None
                    
                    if pred_class is not None and 0 <= pred_class < len(label_encoder.classes_):
                        ml_prediction = normalize_label(label_encoder.inverse_transform([pred_class])[0])
                    else:
                        ml_prediction = "Unknown"
                    
                    # Apply heuristic enhancement
                    dns_input_lower = dns_input.lower()
                    heuristic_prediction = apply_dns_heuristics(dns_input_lower)
                    
                    # Use ML prediction if it's not Benign and not Unknown, otherwise use heuristic
                    if ml_prediction not in ["Benign", "Unknown"]:
                        prediction = ml_prediction
                    else:
                        prediction = heuristic_prediction
                    
                    # Final fallback if heuristics also miss
                    if not prediction:
                        prediction = "Benign"
                    
            except Exception as e:
                error_message = f"Error: {str(e)}"
    
    if prediction and prediction != "Benign":
        output_label = f"Malicious ({prediction})"
    else:
        output_label = "Benign"

    if request.method == "POST" and prediction and not error_message:
        try:
            save_detection_data(current_user.username, dns_input, model_choice, output_label)
        except psycopg.Error:
            app.logger.exception(
                "Failed to save DNS detection data for user %s", current_user.username
            )
            error_message = "Detection completed, but the result could not be saved."

    return render_template("detection.html", prediction=output_label, model_type=model_choice, error=error_message, dns_input=dns_input)

if __name__ == "__main__":
    app.run(debug=True)
