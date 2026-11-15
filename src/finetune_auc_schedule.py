"""AUC-based learning-rate and stopping experiment; validation data only."""
import argparse
import json
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from src.config import MODEL_DIR, OUTPUT_DIR, PROCESSED_DIR, SEED
from src.data import make_dataset
from src.models import compile_model
from src.train import class_weights, evaluate


def prepare_model(source, dropout):
    model = tf.keras.models.load_model(source, compile=False)
    heads = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)]
    if len(heads) != 1:
        raise ValueError("Expected exactly one classifier dropout layer")
    heads[0].rate = dropout
    backbones = [layer for layer in model.layers
                 if isinstance(layer, tf.keras.Model) and layer.name != "augmentation"]
    if len(backbones) != 1:
        raise ValueError("Expected one backbone")
    backbone = backbones[0]
    backbone.trainable = True
    freeze_until = int(len(backbone.layers) * 0.75)
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= freeze_until and not isinstance(layer, tf.keras.layers.BatchNormalization)
    compile_model(model, 1e-5)
    return model


def auc_callbacks(run_name, patience):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc', mode='max', min_delta=0.001,
            patience=patience, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_auc', mode='max', min_delta=0.001,
            factor=0.3, patience=2, min_lr=1e-7, verbose=1),
        # Save the exact highest AUC, even when a small gain does not reset patience.
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / f'{run_name}_fine.keras', monitor='val_auc',
            mode='max', save_best_only=True),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='mobilenetv3large_auc_schedule')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name):
        parser.error('Invalid run name')
    if min(args.epochs,args.batch_size,args.patience) < 1:
        parser.error('Epochs, batch size and patience must be positive')
    source = MODEL_DIR / 'mobilenetv3large_30epochs_head.keras'
    final = MODEL_DIR / f'{args.run_name}.keras'
    checkpoint = MODEL_DIR / f'{args.run_name}_fine.keras'
    log = OUTPUT_DIR / f'{args.run_name}_epochs.csv'
    if not args.check_only and any(p.exists() for p in [final,checkpoint,log]):
        parser.error('Experiment output already exists; choose a new --run-name')
    tf.keras.utils.set_random_seed(SEED)
    model = prepare_model(source, 0.35)
    if args.check_only:
        assert model.get_config()['layers']
        dropout = next(layer for layer in model.layers if isinstance(layer,tf.keras.layers.Dropout))
        assert dropout.rate == .35 and model.trainable_weights
        prediction = model(tf.zeros((1,224,224,3)),training=False).numpy()
        assert np.isfinite(prediction).all()
        print('Checkpoint loads; dropout 0.35, fine-tuning layers, and inference verified.')
        return
    train_df = pd.read_csv(PROCESSED_DIR / 'train.csv')
    val_df = pd.read_csv(PROCESSED_DIR / 'val.csv')
    train_ds = make_dataset(train_df,args.batch_size,training=True)
    val_ds = make_dataset(val_df,args.batch_size)
    print('AUC schedule: minimum improvement 0.001; reduce LR after 2 stale epochs.',flush=True)
    print('Fine-tuning from the saved head checkpoint with dropout 0.35.',flush=True)
    print('The app model is preserved. This experiment does not use the test set.',flush=True)
    history = model.fit(train_ds,validation_data=val_ds,epochs=args.epochs,
                        class_weight=class_weights(train_df.label.to_numpy()),
                        callbacks=auc_callbacks(args.run_name,args.patience)+[
                            tf.keras.callbacks.CSVLogger(str(log))],verbose=2)
    model = tf.keras.models.load_model(checkpoint)
    model.save(final)
    metrics = {str(threshold): evaluate(model,val_ds,val_df,threshold)
               for threshold in [.35,.5]}
    result = {'split':'validation','source_checkpoint':source.name,
              'dropout':.35,'learning_rate':1e-5,'seed':SEED,
              'schedule':{'monitor':'val_auc','mode':'max','min_delta':0.001,'lr_patience':2,'lr_factor':0.3,'min_lr':1e-7},
              'arguments':vars(args),'history':history.history,
              'metrics_by_threshold':metrics}
    report = OUTPUT_DIR / f'{args.run_name}_validation.json'
    report.write_text(json.dumps(result,indent=2))
    print(json.dumps(metrics,indent=2))
    print(f'Saved experiment: {final}\nValidation report: {report}')


if __name__ == '__main__':
    main()
