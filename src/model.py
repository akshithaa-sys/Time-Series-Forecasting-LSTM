"""
model.py

Defines the LSTM model architecture.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


def build_lstm_model(input_shape):
    """
    Build and compile an LSTM model.

    Parameters
    ----------
    input_shape : tuple
        Shape of the input data (time_steps, features)

    Returns
    -------
    model : tensorflow.keras.Model
        Compiled LSTM model
    """

    model = Sequential()

    # First LSTM Layer
    model.add(
        LSTM(
            units=64,
            return_sequences=True,
            input_shape=input_shape
        )
    )

    model.add(Dropout(0.2))

    # Second LSTM Layer
    model.add(
        LSTM(
            units=64,
            return_sequences=False
        )
    )

    model.add(Dropout(0.2))

    # Output Layer
    model.add(Dense(1))

    # Compile Model
    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )

    return model


# ---------------------------------------------------------
# Test Model
# ---------------------------------------------------------

if __name__ == "__main__":

    model = build_lstm_model((60, 1))

    model.summary()