"""HTTP boundary for fruit inference. Business records live in Next.js."""
import os
from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge
import my_tf_mod


def create_app(predictor=my_tf_mod):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 11 * 1024 * 1024
    CORS(app, resources={r'/api/*': {'origins': os.getenv('CORS_ORIGINS', 'http://localhost:3000').split(',')}})

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(success=False, error='Anh vuot gioi han 10 MB'), 413

    @app.get('/api/health')
    def health():
        try:
            return jsonify(status='ok', models_loaded=True, **predictor.capabilities())
        except Exception:
            app.logger.exception('Model initialization failed')
            return jsonify(status='error', models_loaded=False), 503

    @app.post('/api/predict')
    def predict():
        file = request.files.get('file')
        if file is None or not file.filename:
            return jsonify(success=False, error="Vui long gui anh voi key 'file'"), 400
        raw = file.read(10 * 1024 * 1024 + 1)
        if len(raw) > 10 * 1024 * 1024:
            return jsonify(success=False, error='Anh vuot gioi han 10 MB'), 413
        try:
            return jsonify(predictor.predict(raw, request.form.get('crop_type', 'auto')))
        except ValueError as exc:
            return jsonify(success=False, error=str(exc)), 422
        except Exception:
            app.logger.exception('Inference failed')
            return jsonify(success=False, error='Khong the phan tich anh luc nay'), 503

    return app


app = create_app()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', '5000')), debug=False)
