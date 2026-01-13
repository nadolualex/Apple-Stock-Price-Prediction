"""
LSTM Model for Apple Stock Price Prediction
Uses TensorFlow/Keras for deep learning
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

from data_loader import load_data, prepare_sequences_for_lstm
from metrics import (
    calculate_metrics, print_metrics, save_results,
    plot_predictions, plot_residuals
)
from config import (
    RESULTS_DIR, RANDOM_STATE,
    LSTM_SEQUENCE_LENGTH, LSTM_EPOCHS, LSTM_BATCH_SIZE
)

# Set random seeds for reproducibility
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


def build_lstm_model(input_shape: tuple, units: int = 50) -> Sequential:
    """Build LSTM model architecture"""
    model = Sequential([
        # First LSTM layer with return sequences for stacking
        LSTM(units=units, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        
        # Second LSTM layer
        LSTM(units=units, return_sequences=True),
        Dropout(0.2),
        
        # Third LSTM layer
        LSTM(units=units, return_sequences=False),
        Dropout(0.2),
        
        # Dense layers
        Dense(units=25, activation="relu"),
        Dense(units=1)
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )
    
    return model


def build_bidirectional_lstm(input_shape: tuple, units: int = 50) -> Sequential:
    """Build Bidirectional LSTM model (alternative architecture)"""
    model = Sequential([
        Bidirectional(LSTM(units=units, return_sequences=True), input_shape=input_shape),
        Dropout(0.2),
        
        Bidirectional(LSTM(units=units, return_sequences=False)),
        Dropout(0.2),
        
        Dense(units=25, activation="relu"),
        Dense(units=1)
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )
    
    return model


def train_lstm(use_bidirectional: bool = False):
    """Train and evaluate LSTM model"""
    
    print("="*60)
    print("LSTM MODEL")
    print("="*60)
    
    # Load and prepare sequential data
    print("\n1. Loading and preparing sequential data...")
    df = load_data()
    data = prepare_sequences_for_lstm(df, sequence_length=LSTM_SEQUENCE_LENGTH)
    
    print(f"X_train shape: {data['X_train'].shape}")
    print(f"X_val shape: {data['X_val'].shape}")
    print(f"X_test shape: {data['X_test'].shape}")
    
    # Build model
    print("\n2. Building LSTM model...")
    input_shape = (data["X_train"].shape[1], data["X_train"].shape[2])
    
    if use_bidirectional:
        model = build_bidirectional_lstm(input_shape)
        model_name = "Bidirectional LSTM"
    else:
        model = build_lstm_model(input_shape)
        model_name = "LSTM"
    
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.0001,
            verbose=1
        ),
        ModelCheckpoint(
            str(RESULTS_DIR / "lstm_best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train model
    print("\n3. Training LSTM...")
    history = model.fit(
        data["X_train"], data["y_train"],
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH_SIZE,
        validation_data=(data["X_val"], data["y_val"]),
        callbacks=callbacks,
        verbose=1
    )
    
    # Plot training history
    plot_training_history(history, model_name)
    
    # Predictions (scaled)
    print("\n4. Making predictions...")
    y_train_pred_scaled = model.predict(data["X_train"], verbose=0)
    y_val_pred_scaled = model.predict(data["X_val"], verbose=0)
    y_test_pred_scaled = model.predict(data["X_test"], verbose=0)
    
    # Inverse transform to get actual prices
    target_scaler = data["target_scaler"]
    
    y_train_pred = target_scaler.inverse_transform(y_train_pred_scaled).flatten()
    y_val_pred = target_scaler.inverse_transform(y_val_pred_scaled).flatten()
    y_test_pred = target_scaler.inverse_transform(y_test_pred_scaled).flatten()
    
    y_train_actual = target_scaler.inverse_transform(data["y_train"].reshape(-1, 1)).flatten()
    y_val_actual = target_scaler.inverse_transform(data["y_val"].reshape(-1, 1)).flatten()
    y_test_actual = target_scaler.inverse_transform(data["y_test"].reshape(-1, 1)).flatten()
    
    # Calculate metrics
    train_metrics = calculate_metrics(y_train_actual, y_train_pred)
    val_metrics = calculate_metrics(y_val_actual, y_val_pred)
    test_metrics = calculate_metrics(y_test_actual, y_test_pred)
    
    # Print results
    print_metrics(train_metrics, model_name, "Train")
    print_metrics(val_metrics, model_name, "Validation")
    print_metrics(test_metrics, model_name, "Test")
    
    # Save results
    print("\n5. Saving results...")
    save_results(
        model_name.replace(" ", "_"),
        train_metrics, val_metrics, test_metrics,
        predictions={
            "date": data["test_dates"],
            "actual": y_test_actual,
            "predicted": y_test_pred
        }
    )
    
    # Save model
    model.save(RESULTS_DIR / "lstm_model.keras")
    print(f"Model saved to {RESULTS_DIR / 'lstm_model.keras'}")
    
    # Plots
    print("\n6. Generating plots...")
    plot_predictions(
        data["test_dates"], y_test_actual, y_test_pred,
        model_name, "Test"
    )
    plot_residuals(y_test_actual, y_test_pred, model_name)
    
    return model, test_metrics


def plot_training_history(history, model_name: str):
    """Plot training and validation loss"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.history["loss"], label="Training Loss")
    axes[0].plot(history.history["val_loss"], label="Validation Loss")
    axes[0].set_title(f"{model_name} - Loss Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (MSE)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history["mae"], label="Training MAE")
    axes[1].plot(history.history["val_mae"], label="Validation MAE")
    axes[1].set_title(f"{model_name} - MAE Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_training_history.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    # Set use_bidirectional=True for bidirectional LSTM
    model, metrics = train_lstm(use_bidirectional=False)
