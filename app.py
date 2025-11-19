import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import train_model  # Import the library we just created

# --- PAGE CONFIG ---
st.set_page_config(page_title="AlphaStream | Quant Research", layout="wide")
st.title("AlphaStream: Real-Time Model Training & Consensus")

# --- SIDEBAR ---
st.sidebar.header("Strategy Settings")
ticker_input = st.sidebar.text_input("Ticker Symbol (Crypto/Stock)", "BTC-USD")
st.sidebar.caption("Examples: BTC-USD, ETH-USD, AAPL, TSLA")

run_btn = st.sidebar.button("Train Models & Predict", type="primary")

# --- MAIN LOGIC ---
if run_btn:
    try:
        # 1. Placeholder for progress
        status_text = st.empty()
        progress_bar = st.progress(0)
        
        # 2. Run Training Pipeline
        status_text.info(f"Starting live training session for {ticker_input}. Please wait...")
        progress_bar.progress(10)
        
        # Call the function from train_model.py
        artifacts = train_model.train_pipeline(ticker_input, status_text)
        
        progress_bar.progress(100)
        status_text.empty() # Clear status message
        
        # 3. Extract Results
        models = artifacts['models']
        metrics = artifacts['metrics']
        scaler = artifacts['scaler']
        last_seq = artifacts['last_sequence']
        df = artifacts['df']
        
        # 4. Run Inference (Predict Next Day)
        predictions = {}
        for name, model in models.items():
            with torch.no_grad():
                if hasattr(model, 'reset_hidden'):
                    model.reset_hidden()
                
                # Reshape for model input
                seq_tensor = last_seq.reshape(1, -1) 
                # Actually last_seq is already tensor from training return, 
                # but shape might need adjustment depending on model class expectance
                # The model expects (Seq, Batch, Feat) usually handled in forward
                
                pred_scaled = model(last_seq)
                pred_price = scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0][0]
                predictions[name] = pred_price

        # 5. Display Dashboard
        
        # A. Metrics Row
        # Fix: Use iloc[:, 0] to grab the first column regardless of its name
        # This prevents KeyError 'Close' if the renaming failed
        try:
            val = df.iloc[-1, 0] # Last row, First column
            current_price = val.item() if hasattr(val, 'item') else float(val)
        except Exception as e:
            st.error(f"Error reading price: {e}")
            current_price = 0.0

        ensemble_avg = sum(predictions.values()) / len(predictions)
        
        st.subheader(f"Results for {ticker_input}")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Current Price", f"${current_price:,.2f}")
        col2.metric("Ensemble Prediction", f"${ensemble_avg:,.2f}", 
                    delta=f"{ensemble_avg - current_price:.2f}",
                    delta_color="normal")
        
        # Find best model (lowest training loss)
        best_model_name = min(metrics, key=metrics.get)
        col3.metric("Best Model (Lowest Loss)", best_model_name)
        col4.metric("Training Loss (MSE)", f"{metrics[best_model_name]:.5f}")

        st.divider()

        # B. Model Cards
        c1, c2, c3 = st.columns(3)
        
        with c1:
            st.info("LSTM")
            st.metric("Forecast", f"${predictions['LSTM']:,.2f}")
            st.caption(f"Training Loss: {metrics['LSTM']:.5f}")
            
        with c2:
            st.info("GRU")
            st.metric("Forecast", f"${predictions['GRU']:,.2f}")
            st.caption(f"Training Loss: {metrics['GRU']:.5f}")
            
        with c3:
            st.info("Transformer")
            st.metric("Forecast", f"${predictions['Transformer']:,.2f}")
            st.caption(f"Training Loss: {metrics['Transformer']:.5f}")

        # C. Visualization
        st.subheader("Price History & Projections")
        
        fig, ax = plt.subplots(figsize=(12, 5))
        
        # Plot last 90 days
        recent_df = df.tail(90)
        ax.plot(recent_df.index, recent_df['Close'], label='Historical Price', color='black', alpha=0.6)
        
        # Plot predictions
        next_date = recent_df.index[-1] + pd.Timedelta(days=1)
        
        colors = {'LSTM': 'blue', 'GRU': 'orange', 'Transformer': 'purple'}
        
        for name, price in predictions.items():
            ax.scatter(next_date, price, color=colors[name], label=f'{name} Prediction', s=100, zorder=5)
            
        ax.set_title(f"{ticker_input} - Next Day Forecast")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        
    except Exception as e:
        st.error(f"An error occurred: {e}")
        st.exception(e)

else:
    st.info("Enter a ticker symbol in the sidebar and click 'Train Models' to start.")
    st.markdown("""
    ### How this works (Research-to-Production Pipeline):
    1.  **Data Ingestion:** Downloads live data (last 2 years) for your specific ticker.
    2.  **Preprocessing:** Normalizes data (-1 to 1) and creates time-sequences.
    3.  **Live Training:** Initializes 3 distinct architectures (LSTM, GRU, Transformer) and trains them on the fly.
    4.  **Consensus:** Compares the results to generate a high-confidence trade signal.
    """)