"""Model metadata and probability rules independent of TensorFlow."""
import math
from pathlib import Path

TARGET_FRUITS = ('apple', 'banana', 'orange', 'mango', 'dragon_fruit')


def validate_spec(spec, task):
    required = {'path', 'version', 'labels', 'input_size', 'preprocessing', 'review_required'}
    if not isinstance(spec, dict) or not required.issubset(spec):
        raise ValueError(f'Incomplete {task} metadata')
    labels = spec['labels']
    allowed = TARGET_FRUITS if task == 'fruit' else ('fresh', 'rotten')
    if not isinstance(labels, list) or not labels or len(set(labels)) != len(labels):
        raise ValueError('Labels must be an ordered list without duplicates')
    if not set(labels).issubset(allowed) or (task == 'quality' and set(labels) != set(allowed)):
        raise ValueError('Invalid labels')
    size = spec['input_size']
    if not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or not 32 <= x <= 1024 for x in size):
        raise ValueError('Invalid input size')
    if spec['preprocessing'] not in ('raw_rgb', 'unit_rgb'):
        raise ValueError('Unsupported preprocessing')
    if type(spec['review_required']) is not bool:
        raise ValueError('review_required must be boolean')
    if not isinstance(spec['version'], str) or not spec['version'].strip():
        raise ValueError('Missing model version')
    if not isinstance(spec['path'], str) or not spec['path'].strip():
        raise ValueError('Missing model path')
    if task == 'quality':
        scope = spec.get('supported_fruits', [])
        if not scope or not set(scope).issubset(TARGET_FRUITS):
            raise ValueError('Quality model must declare supported fruits')
        if 'sigmoid_positive_label' in spec and spec['sigmoid_positive_label'] not in labels:
            raise ValueError('Invalid positive label')
    return spec


def prediction_percentages(values, labels, positive_label=None):
    values = [float(x) for x in values]
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError('Invalid model probabilities')
    if positive_label is not None:
        if len(values) != 1 or len(labels) != 2 or positive_label not in labels:
            raise ValueError('Sigmoid output does not match metadata')
        probabilities = {label: values[0] if label == positive_label else 1 - values[0] for label in labels}
    else:
        if len(values) != len(labels) or abs(sum(values) - 1) > .001:
            raise ValueError('Softmax output does not match metadata')
        probabilities = dict(zip(labels, values))
    return {label: round(value * 100, 3) for label, value in probabilities.items()}


def resolve_model_path(config_path, model_path):
    path = Path(model_path)
    return path if path.is_absolute() else Path(config_path).resolve().parent / path
