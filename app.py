from flask import Flask, jsonify, request
from tensorflow import keras
import numpy as np
import tensorflow as tf

app = Flask(__name__)

# Charger le modele
model = keras.models.load_model('minist_model.h5')

# Definir une route pour la prediction
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    # Verification des donnees
    if 'image' not in data:
        return jsonify({'error': 'No image provided'}), 400
    image_data = np.array(data['image'])
    # Redimensionnement des images pour les reseaux fully connected
    image_data = image_data.reshape(1, 784)
    image_data = image_data.astype('float32') / 255.0

    # Faire la prediction
    prediction = model.predict(image_data)
    predicted_class = np.argmax(prediction, axis=1)[0]

    # Retourner la prediction
    return jsonify({
        'prediction': int(predicted_class),
        'probability': prediction.tolist()
    })

if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0", port=5000)
