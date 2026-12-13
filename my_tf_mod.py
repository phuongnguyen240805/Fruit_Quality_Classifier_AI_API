"""Inference with explicit label order, preprocessing and model provenance."""
import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import threading
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
import tensorflow as tf

from model_contract import prediction_percentages, resolve_model_path, validate_spec

Image.MAX_IMAGE_PIXELS = 20_000_000
_lock = threading.Lock()
_models = None


def load_models():
    global _models
    with _lock:
        if _models is None:
            config_path = Path(os.environ.get('MODEL_CONFIG', Path(__file__).parent / 'models/candidate-v1/candidate.json'))
            config = json.loads(config_path.read_text(encoding='utf-8-sig'))
            loaded = {}
            for task in ('fruit', 'quality'):
                spec = validate_spec(config[task], task)
                model_path = resolve_model_path(config_path, spec['path'])
                if spec.get('model_sha256') and hashlib.sha256(model_path.read_bytes()).hexdigest() != spec['model_sha256']:
                    raise ValueError(f'{task} model checksum mismatch')
                model = tf.keras.models.load_model(model_path, compile=False)
                height, width = spec['input_size']
                if tuple(model.input_shape[1:]) != (height, width, 3):
                    raise ValueError(f'{task} input shape does not match metadata')
                output_count = 1 if spec.get('sigmoid_positive_label') else len(spec['labels'])
                if model.output_shape[-1] != output_count:
                    raise ValueError(f'{task} output shape does not match metadata')
                loaded[task] = (model, spec)
            _models = loaded
    return _models


def capabilities():
    models = load_models()
    return {
        'supported_fruits': models['fruit'][1]['labels'],
        'quality_supported_fruits': models['quality'][1]['supported_fruits'],
        'model_versions': {task: spec['version'] for task, (_, spec) in models.items()},
        'review_required': any(spec['review_required'] for _, spec in models.values()),
    }


def decode_image(raw_bytes):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw_bytes)) as source:
                if source.format not in ('JPEG', 'PNG', 'WEBP'):
                    raise ValueError('Chi ho tro JPEG, PNG, WEBP')
                source.load()
                return ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('Anh khong hop le hoac co qua nhieu pixel') from exc


def prepare_image(pil_image, spec):
    height, width = spec['input_size']
    image = pil_image.resize((width, height), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32)
    if spec['preprocessing'] == 'unit_rgb':
        values = values / 255.0
    return np.expand_dims(values, 0)


def img_to_base64(pil_image, max_size=(800, 800)):
    image = pil_image.copy()
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    buf = BytesIO()
    image.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def generate_gradcam(values, model, spec, target_label, original, alpha=.65):
    conv = next((layer for layer in reversed(model.layers)
                 if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D))), None)
    if conv is None:
        raise ValueError('No convolution layer available for Grad-CAM')
    grad_model = tf.keras.Model(model.inputs, [conv.output, model.output])
    with tf.GradientTape() as tape:
        features, predictions = grad_model(values, training=False)
        positive = spec.get('sigmoid_positive_label')
        if positive:
            score = predictions[:, 0] if target_label == positive else 1.0 - predictions[:, 0]
        else:
            score = predictions[:, spec['labels'].index(target_label)]
    grads = tape.gradient(score, features)
    if grads is None:
        raise ValueError('Grad-CAM gradient unavailable')
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.nn.relu(tf.reduce_sum(features[0] * weights, axis=-1))
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap)).numpy()
    image = original.copy()
    image.thumbnail((800, 800), Image.Resampling.LANCZOS)
    heat = Image.fromarray(np.uint8(heatmap * 255)).resize(image.size, Image.Resampling.BILINEAR)
    intensity = np.asarray(heat, dtype=np.float32) / 255
    # Jet-like scale: blue (low contribution), cyan/green, yellow, red (high).
    # The scale only visualizes the computed Grad-CAM; it never modifies scores.
    color = np.stack([
        np.clip(1.5 - np.abs(4 * intensity - 3), 0, 1),
        np.clip(1.5 - np.abs(4 * intensity - 2), 0, 1),
        np.clip(1.5 - np.abs(4 * intensity - 1), 0, 1),
    ], axis=-1) * 255
    if not np.any(heatmap > 0):
        return img_to_base64(image)
    overlay = np.uint8(np.asarray(image) * (1 - alpha) + color * alpha)
    return img_to_base64(Image.fromarray(overlay))


def predict(raw_bytes, requested_crop='auto'):
    models = load_models()
    original = decode_image(raw_bytes)
    fruit_model, fruit_spec = models['fruit']
    quality_model, quality_spec = models['quality']
    if requested_crop != 'auto' and requested_crop not in fruit_spec['labels']:
        raise ValueError('Loai qua duoc chon chua duoc mo hinh hien tai ho tro')
    with _lock:
        fruit_values = prepare_image(original, fruit_spec)
        fruit = prediction_percentages(fruit_model(fruit_values, training=False).numpy()[0], fruit_spec['labels'])
        best_fruit = max(fruit, key=fruit.get)
        if best_fruit not in quality_spec['supported_fruits']:
            raise ValueError('Mo hinh chat luong chua ho tro loai qua du doan')
        quality_values = prepare_image(original, quality_spec)
        quality = prediction_percentages(quality_model(quality_values, training=False).numpy()[0],
                                         quality_spec['labels'], quality_spec.get('sigmoid_positive_label'))
        status = max(quality, key=quality.get)
        heatmap = generate_gradcam(quality_values, quality_model, quality_spec, status, original)
    reasons = []
    if fruit_spec['review_required'] or quality_spec['review_required']:
        reasons.append('model_not_validated')
    if requested_crop != 'auto' and requested_crop != best_fruit:
        reasons.append('expected_fruit_mismatch')
    return {
        'success': True,
        'fruit_predictions': fruit,
        'quality_predictions': quality,
        'best_fruit': best_fruit,
        'best_fruit_confidence': fruit[best_fruit],
        'quality_status': status,
        'quality_confidence': quality[status],
        'original_image': 'data:image/png;base64,' + img_to_base64(original),
        'heatmap_image': 'data:image/png;base64,' + heatmap,
        'heatmap_target': status,
        'review_required': bool(reasons),
        'review_reasons': reasons,
        'model_versions': {'fruit': fruit_spec['version'], 'quality': quality_spec['version']},
        'supported_fruits': fruit_spec['labels'],
    }
