from flask import Flask, request
import pandas as pd
import joblib

# Load model and preprocessing objects
model = joblib.load('model.pkl')
imputer = joblib.load('imputer.pkl')
columns = joblib.load('columns.pkl')  # Columns used during training

# Initialize Flask app
app = Flask(__name__)

# Home route → Form input
@app.route('/')
def home():
    # Dynamically generate form fields based on model columns
    form_fields = ""
    for col in columns:
        form_fields += f'<label>{col}:</label><input type="text" name="{col}"><br><br>'
    
    return f'''
    <!DOCTYPE html>
    <html>
    <head><title>Rainfall Prediction</title></head>
    <body>
        <h2>🌦️ Rainfall Prediction Form</h2>
        <form action="/predict" method="post">
            {form_fields}
            <input type="submit" value="Predict">
        </form>
    </body>
    </html>
    '''

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect only the columns expected by the model
        input_data = {}
        for col in columns:
            value = request.form.get(col, 0)  # default to 0 if user leaves it blank
            input_data[col] = float(value)

        # Create DataFrame
        input_df = pd.DataFrame([input_data], columns=columns)

        # Impute missing values
        input_df = pd.DataFrame(imputer.transform(input_df), columns=columns)

        # Make prediction
        prediction = model.predict(input_df)[0]
        output = "YES 🌧️" if prediction == 1 else "NO ☀️"

        # Return result page
        return f'''
        <!DOCTYPE html>
        <html>
        <head><title>Prediction Result</title></head>
        <body>
            <h2>🌧️ Will it rain tomorrow?</h2>
            <h3>Prediction: <span style="color:blue;">{output}</span></h3>
            <a href="/">🔙 Try Again</a>
        </body>
        </html>
        '''
    except Exception as e:
        return f"<h3>❌ Error: {e}</h3>"

# Run Flask
if __name__ == '__main__':
    app.run(debug=True)
