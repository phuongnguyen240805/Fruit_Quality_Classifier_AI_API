"""Train/evaluate five-fruit MobileNetV2 models using an audited grouped manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from training.manifest import FRUITS, audit, read_manifest


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'evaluate'))
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--task', choices=('fruit', 'quality'), required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--model', help='Required for evaluate')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--fine-tune-epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--allow-provisional-groups', action='store_true', help='Exploratory experiment only; physical-fruit independence is not verified')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    provisional = any(row.get('group_method') == 'perceptual_candidate' for row in rows)
    if provisional and not args.allow_provisional_groups:
        parser.error('Review physical-fruit/session groups or explicitly opt into a provisional experiment')
    report = audit(rows)
    if not report['ready']:
        raise SystemExit(json.dumps(report, indent=2))
    if args.epochs < 1 or args.fine_tune_epochs < 0 or args.batch_size < 1:
        parser.error('Invalid training parameters')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / f'{args.task}.keras'
    if args.mode == 'train' and (model_path.exists() or (output / f'{args.task}.json').exists()):
        parser.error('Use a new output directory; existing models must not be overwritten')
    import numpy as np
    os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
    import tensorflow as tf
    from PIL import Image, ImageOps
    from sklearn.metrics import classification_report, confusion_matrix
    tf.keras.utils.set_random_seed(42)
    labels = list(FRUITS) if args.task == 'fruit' else ['fresh', 'rotten']
    field = 'fruit_type' if args.task == 'fruit' else 'quality_label'

    def dataset(selected, training=False):
        def generate():
            for row in selected:
                with Image.open(row['absolute_path']) as source:
                    image = ImageOps.exif_transpose(source).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
                    yield np.asarray(image, dtype=np.float32), np.int32(labels.index(row[field]))
        data = tf.data.Dataset.from_generator(generate, output_signature=(
            tf.TensorSpec((224, 224, 3), tf.float32), tf.TensorSpec((), tf.int32)))
        if training:
            data = data.shuffle(len(selected), seed=42)
        return data.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    if args.mode == 'train':
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip('horizontal'),
            tf.keras.layers.RandomRotation(.05),
            tf.keras.layers.RandomContrast(.1),
        ])
        train = dataset([r for r in rows if r['split'] == 'train'], True)
        train = train.map(lambda x, y: (augmentation(x, training=True), y))
        val = dataset([r for r in rows if r['split'] == 'val'])
        inputs = tf.keras.Input((224, 224, 3), name='rgb')
        scaled = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
        base = tf.keras.applications.MobileNetV2(input_tensor=scaled, include_top=False, weights='imagenet')
        for layer in base.layers:
            layer.trainable = False
        x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        x = tf.keras.layers.Dropout(.2)(x)
        result = tf.keras.layers.Dense(len(labels), activation='softmax', name='scores')(x)
        model = tf.keras.Model(inputs, result)
        counts = np.bincount([labels.index(r[field]) for r in rows if r['split'] == 'train'], minlength=len(labels))
        class_weight = {i: float(sum(counts) / (len(labels) * count)) for i, count in enumerate(counts)}
        def fit(epochs, learning_rate):
            model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                          loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            return model.fit(train, validation_data=val, epochs=epochs, class_weight=class_weight,
                             callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)])
        history = fit(args.epochs, .001)
        model.save(model_path)
        best_loss = min(history.history['val_loss'])
        histories = {'frozen': history.history}
        if args.fine_tune_epochs:
            for layer in base.layers[-30:]:
                if not isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = True
            tuned = fit(args.fine_tune_epochs, .00001)
            histories['fine_tuned'] = tuned.history
            if min(tuned.history['val_loss']) < best_loss:
                model.save(model_path)
        spec = {'path': model_path.name, 'version': args.version, 'labels': labels,
                'input_size': [224, 224], 'preprocessing': 'raw_rgb', 'review_required': True,
                'model_sha256': sha256(model_path), 'manifest_sha256': sha256(args.manifest), 'provisional_groups': provisional}
        if args.task == 'quality':
            spec['supported_fruits'] = list(FRUITS)
        (output / f'{args.task}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
        (output / f'{args.task}-history.json').write_text(json.dumps(histories, indent=2), encoding='utf-8')
        print('Candidate saved. Review remains mandatory. Evaluate before deployment.')
        return

    if not args.model:
        parser.error('--model is required for evaluation')
    model_path = Path(args.model).resolve()
    spec = json.loads(model_path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    if (spec['labels'] != labels or spec['version'] != args.version or
            spec['model_sha256'] != sha256(model_path) or spec['manifest_sha256'] != sha256(args.manifest)):
        parser.error('Model metadata, version or experiment manifest mismatch')
    destination = output / f'{args.task}-{args.split}-metrics.json'
    if destination.exists():
        parser.error('Metrics already exist; use a new output folder to retain experiment history')
    model = tf.keras.models.load_model(model_path, compile=False)
    selected = [r for r in rows if r['split'] == args.split]
    expected = [labels.index(r[field]) for r in selected]
    started = time.perf_counter()
    scores = model.predict(dataset(selected), verbose=0)
    elapsed = time.perf_counter() - started
    predicted = np.argmax(scores, axis=1)
    indices = list(range(len(labels)))
    metrics = {'task': args.task, 'split': args.split, 'version': args.version,
               'model_sha256': sha256(model_path), 'manifest_sha256': sha256(args.manifest),
               'provisional_groups': provisional, 'samples': len(selected), 'seconds_per_image_including_io': elapsed / len(selected),
               'labels': labels, 'confusion_matrix': confusion_matrix(expected, predicted, labels=indices).tolist(),
               'report': classification_report(expected, predicted, labels=indices, target_names=labels, output_dict=True, zero_division=0)}
    if args.task == 'quality':
        metrics['by_fruit'] = {}
        for fruit in FRUITS:
            positions = [i for i, row in enumerate(selected) if row['fruit_type'] == fruit]
            metrics['by_fruit'][fruit] = classification_report(
                [expected[i] for i in positions], [predicted[i] for i in positions], labels=indices,
                target_names=labels, output_dict=True, zero_division=0)
    destination.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
