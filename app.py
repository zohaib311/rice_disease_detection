from flask import Flask

app = Flask(__name__)

@app.route('/')
def home():
    return "Rice Disease Detection Flask App is Running! <br> Great Success!"

if __name__ == '__main__':
    app.run(debug=True)
