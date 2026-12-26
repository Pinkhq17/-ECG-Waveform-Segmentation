"""Train the repository's 1-D U-Net baseline on a prepared NPZ dataset.

Expected NPZ keys: x_train, y_train, x_val, y_val. Signals may be shaped
(N, 280) or (N, 280, 1); labels may be integer class IDs shaped (N, 280)
or one-hot arrays shaped (N, 280, 4).
"""
from pathlib import Path
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from utils.Config import Config
from utils.model import get_model


def _prepare_x(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x[..., None]
    if x.ndim != 3 or x.shape[1:] != (280, 1):
        raise ValueError(f"Expected signals shaped (N, 280) or (N, 280, 1), got {x.shape}")
    return x


def _prepare_y(y):
    y = np.asarray(y)
    if y.ndim == 2:
        if not np.issubdtype(y.dtype, np.integer):
            if not np.allclose(y, np.round(y)):
                raise ValueError("2-D labels must contain integer class IDs 0..3")
        y = keras.utils.to_categorical(y.astype(np.int32), num_classes=4)
    elif y.ndim == 3 and y.shape[-1] == 4:
        y = y.astype(np.float32)
    else:
        raise ValueError(f"Expected labels shaped (N, 280) or (N, 280, 4), got {y.shape}")
    if y.shape[1] != 280:
        raise ValueError(f"Expected label length 280, got {y.shape}")
    return y.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Train the ECG U-Net baseline")
    parser.add_argument("--data", required=True, help="NPZ with x_train, y_train, x_val, y_val")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output", default="resources/ecg_unet.keras")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    with np.load(data_path) as d:
        required = {"x_train", "y_train", "x_val", "y_val"}
        missing = required.difference(d.files)
        if missing:
            raise KeyError(f"NPZ is missing required arrays: {sorted(missing)}")
        x_train, y_train = _prepare_x(d["x_train"]), _prepare_y(d["y_train"])
        x_val, y_val = _prepare_x(d["x_val"]), _prepare_y(d["y_val"])

    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("Signal and label sample counts do not match")
    tf.keras.utils.set_random_seed(1)
    cfg = Config()
    cfg.epochs, cfg.batch_size, cfg.lr = args.epochs, args.batch_size, args.learning_rate
    model = get_model(cfg)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(output), monitor="val_loss", save_best_only=True),
    ]
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs,
              batch_size=args.batch_size, callbacks=callbacks, verbose=1)
    print(f"Best model checkpoint: {output.resolve()}")


if __name__ == "__main__":
    main()
