from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import sqlite3
from transformers import pipeline
from bs4 import BeautifulSoup
import requests

app = Flask(__name__, template_folder='../frontend', static_folder='../frontend')
CORS(app)  # This enables communication with browser extensions

# Database initialization path
DB_NAME = 'history_v2.db'

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_title TEXT,
            company TEXT,
            description TEXT,
            prediction TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Load Fine-tuned DistilBERT model using absolute path
print("Loading fine-tuned DistilBERT model into Hugging Face pipeline...")
try:
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/bert_fake_job_model"))
    classifier = pipeline("text-classification", model=model_path)
    print("Model and database initialized successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    classifier = None

@app.route('/')
def home():
    return render_template('index.html')

# --- Prediction Route ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        job_title = data.get('job_title', '')
        company = data.get('company', '')
        description = data.get('description', '')

        if not description:
            return jsonify({'status': 'error', 'message': 'Job description is required'}), 400

        if not classifier:
            return jsonify({'status': 'error', 'message': 'Model not loaded on server'}), 500

        result = classifier(description[:512])[0]
        label = result['label']
        score = float(result['score'])

        prediction_text = "Fraudulent" if label == "LABEL_1" or label.lower() == "fake" else "Genuine"

        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO history (job_title, company, description, prediction, confidence)
            VALUES (?, ?, ?, ?, ?)
        ''', (job_title, company, description, prediction_text, score))
        conn.commit()
        conn.close()

        return jsonify({
            'status': 'success',
            'prediction': prediction_text,
            'confidence': round(score * 100, 2)
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


# --- URL Scraper Helper Function ---
def scrape_job_details(url):
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code != 200:
            return None, "Failed to fetch webpage. Status code: " + str(response.status_code)
            
        soup = BeautifulSoup(response.text, 'html.parser')
        
        for script in soup(["script", "style"]):
            script.decompose()
            
        title = soup.title.string if soup.title else "Extracted Job Posting"
        text_paragraphs = [p.get_text() for p in soup.find_all(['p', 'li', 'div'])]
        full_text = " ".join(text_paragraphs)
        cleaned_text = " ".join(full_text.split())
        
        return {
            "title": title.strip(),
            "description": cleaned_text[:5000]
        }, None
    except Exception as e:
        return None, str(e)


# --- URL Scraper Route ---
@app.route('/predict-url', methods=['POST'])
def predict_url():
    try:
        data = request.get_json()
        url = data.get('url')
        
        if not url:
            return jsonify({'status': 'error', 'message': 'No URL provided'}), 400
            
        scraped_data, error = scrape_job_details(url)
        if error:
            return jsonify({'status': 'error', 'message': error}), 400
            
        prediction_result = "Unknown"
        confidence_score = 0.0
        
        if classifier:
            res = classifier(scraped_data['description'][:512])[0]
            label = res['label']
            confidence_score = float(res['score'])
            prediction_result = "Fraudulent" if label == "LABEL_1" or label.lower() == "fake" else "Genuine"
            
            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO history (job_title, company, description, prediction, confidence)
                VALUES (?, ?, ?, ?, ?)
            ''', (scraped_data['title'], "Scraped URL Source", scraped_data['description'], prediction_result, confidence_score))
            conn.commit()
            conn.close()

        return jsonify({
            'status': 'success',
            'title': scraped_data['title'],
            'prediction': prediction_result,
            'confidence': round(confidence_score * 100, 2),
            'scraped_preview': scraped_data['description'][:300] + "..."
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


# --- History Route ---
@app.route('/history', methods=['GET'])
def get_history():
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute('SELECT id, job_title, company, prediction, confidence, timestamp FROM history ORDER BY timestamp DESC LIMIT 20')
        rows = cursor.fetchall()
        conn.close()

        history_list = []
        for row in rows:
            history_list.append({
                'id': row[0],
                'job_title': row[1],
                'company': row[2],
                'prediction': row[3],
                'confidence': row[4],
                'timestamp': row[5]
            })

        return jsonify({'status': 'success', 'history': history_list})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


# --- Analytics Route ---
@app.route('/analytics-data', methods=['GET'])
def get_analytics():
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM history')
        total_scans = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM history WHERE prediction = 'Fraudulent'")
        fraud_scans = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM history WHERE prediction = 'Genuine'")
        genuine_scans = cursor.fetchone()[0]
        
        conn.close()

        fraud_percentage = round((fraud_scans / total_scans * 100), 1) if total_scans > 0 else 0

        return jsonify({
            'status': 'success',
            'total_scans': total_scans,
            'fraud_scans': fraud_scans,
            'genuine_scans': genuine_scans,
            'fraud_percentage': fraud_percentage
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)