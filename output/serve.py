from flask import Flask, send_from_directory
app = Flask(__name__)

@app.route('/<path:path>')
def serve(path):
    return send_from_directory('.', path)

app.run(port=9000)