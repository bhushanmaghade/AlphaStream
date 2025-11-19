import yfinance as yf
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import math

# --- CONFIGURATION DEFAULTS ---
LOOKBACK = 60 
EPOCHS = 10  # Enough for demo, low enough for speed
LR = 0.001

# --- MODEL ARCHITECTURES ---

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_layer_size=50, output_size=1):
        super().__init__()
        self.hidden_layer_size = hidden_layer_size
        self.lstm = nn.LSTM(input_size, hidden_layer_size)
        self.linear = nn.Linear(hidden_layer_size, output_size)
        self.hidden_cell = (torch.zeros(1,1,self.hidden_layer_size),
                            torch.zeros(1,1,self.hidden_layer_size))

    def forward(self, input_seq):
        lstm_out, self.hidden_cell = self.lstm(input_seq.view(len(input_seq), 1, -1), self.hidden_cell)
        predictions = self.linear(lstm_out.view(len(input_seq), -1))
        return predictions[-1]
    
    def reset_hidden(self):
        self.hidden_cell = (torch.zeros(1, 1, self.hidden_layer_size),
                            torch.zeros(1, 1, self.hidden_layer_size))

class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_layer_size=50, output_size=1):
        super().__init__()
        self.hidden_layer_size = hidden_layer_size
        self.gru = nn.GRU(input_size, hidden_layer_size)
        self.linear = nn.Linear(hidden_layer_size, output_size)
        self.hidden = torch.zeros(1, 1, self.hidden_layer_size)

    def forward(self, input_seq):
        gru_out, self.hidden = self.gru(input_seq.view(len(input_seq), 1, -1), self.hidden)
        predictions = self.linear(gru_out.view(len(input_seq), -1))
        return predictions[-1]

    def reset_hidden(self):
        self.hidden = torch.zeros(1, 1, self.hidden_layer_size)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(1))

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class TransformerModel(nn.Module):
    def __init__(self, input_size=1, d_model=64, nhead=4, num_layers=2, output_size=1):
        super().__init__()
        self.input_fc = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.decoder = nn.Linear(d_model, output_size)

    def forward(self, input_seq):
        x = input_seq.view(len(input_seq), 1, -1)
        x = self.input_fc(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x[-1, :, :]
        return self.decoder(x)

# --- HELPER FUNCTIONS ---

def get_data(ticker):
    """Robust data fetching handling YFinance updates"""
    # Download data
    df = yf.download(ticker, period='2y', interval='1d', progress=False)
    
    # 1. Handle MultiIndex columns (New YFinance version issue)
    if isinstance(df.columns, pd.MultiIndex):
        try:
            # This typically leaves the Ticker as the column name (e.g. 'BTC-USD')
            df = df.xs('Close', level=0, axis=1)
        except:
            # Fallback
            df = df.iloc[:, 3] # Assuming Close is usually the 4th column
            df = df.to_frame()
            
    # 2. Handle Standard columns
    elif 'Close' in df.columns:
        df = df[['Close']]
    
    # 3. FORCE the column name to be 'Close' so app.py can find it
    df.columns = ['Close']
    
    # Ensure it's a DataFrame not a Series
    if isinstance(df, pd.Series):
        df = df.to_frame(name='Close')
        
    return df

def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data)-seq_length-1):
        x = data[i:(i+seq_length)]
        y = data[i+seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# --- MAIN TRAINING PIPELINE (Called by App.py) ---
def train_pipeline(ticker, status_placeholder=None):
    
    # 1. Data Loading
    if status_placeholder: status_placeholder.text(f"Fetching data for {ticker}...")
    df = get_data(ticker)
    
    if df.empty:
        raise ValueError("No data found for ticker.")

    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler(feature_range=(-1, 1))
    data_scaled = scaler.fit_transform(df.values.reshape(-1, 1))

    X, y = create_sequences(data_scaled, LOOKBACK)
    
    if len(X) < 10:
        raise ValueError("Not enough data points to train.")

    X_train = torch.from_numpy(X).float()
    y_train = torch.from_numpy(y).float()

    models_to_train = [
        ("LSTM", LSTMModel),
        ("GRU", GRUModel),
        ("Transformer", TransformerModel)
    ]

    trained_models = {}
    model_metrics = {}

    # 2. Training Loop
    for name, model_class in models_to_train:
        if status_placeholder: status_placeholder.text(f"Training {name} Model...")
        
        model = model_class()
        loss_function = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)

        final_loss = 0
        for i in range(EPOCHS):
            running_loss = 0.0
            for seq, labels in zip(X_train, y_train):
                optimizer.zero_grad()
                if hasattr(model, 'reset_hidden'):
                    model.reset_hidden()

                y_pred = model(seq)
                single_loss = loss_function(y_pred, labels)
                single_loss.backward()
                optimizer.step()
                running_loss += single_loss.item()
            
            final_loss = running_loss / len(X_train)
        
        trained_models[name] = model
        model_metrics[name] = final_loss
    
    if status_placeholder: status_placeholder.text("Finalizing...")
    
    # Return artifacts needed for inference
    return {
        'models': trained_models,
        'metrics': model_metrics,
        'scaler': scaler,
        'last_sequence': X_train[-1], # The very last known sequence for next-day prediction
        'df': df # Return data for plotting
    }

if __name__ == "__main__":
    # Test standalone
    print("Testing standalone training...")
    results = train_pipeline("BTC-USD")
    print("Done.")