from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend requests

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Prepare features array
        features = np.array([[
            float(data['area']),
            int(data['bedrooms']),
            int(data['bathrooms']),
            int(data['stories']),
            int(data['mainroad']),
            int(data['guestroom']),
            int(data['basement']),
            int(data['hotwaterheating']),
            int(data['airconditioning']),
            int(data['parking']),
            int(data['prefarea']),
            int(data['furnishingstatus']),
            int(data['target_year']) - 2025  # years_from_now
        ]])
        
        # Scale and predict
        features_scaled = scaler.transform(features)
        price = model.predict(features_scaled)[0]
        
        return jsonify({
            'success': True,
            'predicted_price': float(price)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
