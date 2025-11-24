# app.py
from flask import Flask, request, jsonify, send_from_directory
from scorer import load_rubric_and_score
import os

app = Flask(__name__, static_folder='frontend')

# Endpoint to score a transcript
@app.route('/score', methods=['POST'])
def score_endpoint():
    data = request.json or {}
    transcript = data.get('transcript', '')
    if not transcript:
        return jsonify({'error': 'No transcript provided'}), 400

    # Use the rubric file provided by the case study (do not modify it).
    rubric_path = 'Case study for interns.xlsx'

    results = load_rubric_and_score(rubric_path, transcript)
    return jsonify(results)

# Serve static frontend files
@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
