# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import whisper
from dataset_loader import prepare_dataset
from deepgram_stream import DeepgramStreamer
from ceef_model import CEEFModel, TOKENIZER
from config import *
import soundfile as sf
import os

def collate_fn(batch):
    return batch

def train():
    print("=== CEEF TRAINING START ===")
    
    # 1. Prepare Data
    print("Loading dataset...")
    raw_samples = prepare_dataset() # List of (audio_path, text)
    # Use a small subset for quick demo training if needed, or full set
    # raw_samples = raw_samples[:20] 
    
    dataloader = DataLoader(raw_samples, batch_size=1, shuffle=True, collate_fn=collate_fn)
    
    # 2. Initialize Model
    print(f"Initializing model on {DEVICE}...")
    model = CEEFModel().to(DEVICE)
    model.train()
    
    # Freeze Whisper parameters (PEFT)
    for param in model.whisper.parameters():
        param.requires_grad = False
        
    # Only train the new fusion components
    trainable_params = []
    for name, param in model.named_parameters():
        if "fusion" in name or "projector" in name or "gate" in name:
            param.requires_grad = True
            trainable_params.append(param)
            print(f"Training: {name}")
            
    optimizer = optim.AdamW(trainable_params, lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    dg = DeepgramStreamer()
    
    EPOCHS = 5
    
    for epoch in range(EPOCHS):
        total_loss = 0
        count = 0
        
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        
        for batch in dataloader:
            # Batch size is 1 for simplicity in this demo
            audio_path, ref_text = batch[0]
            
            try:
                # --- Prepare Inputs ---
                wav_np, sr = sf.read(audio_path)
                if wav_np.ndim > 1: wav_np = wav_np.mean(axis=1)
                wav = torch.from_numpy(wav_np).float()
                if sr != SAMPLE_RATE:
                    wav = torch.from_numpy(whisper.audio.resample(wav.numpy(), sr, SAMPLE_RATE))
                wav = wav.to(DEVICE)
                
                wav_fixed = whisper.pad_or_trim(wav)
                mel = whisper.log_mel_spectrogram(wav_fixed).unsqueeze(0).to(DEVICE)
                
                # --- Get Hints ---
                # In a real training loop, you might pre-compute these to save API calls
                hints = dg.transcribe(wav)
                h_emb, h_time = dg.build_embeddings(hints)
                
                # --- Forward Pass ---
                enc = model.encode(mel, h_emb, h_time)
                
                # Prepare Decoder Targets
                # We need tokenized reference text
                # Prepend SOT, Append EOT
                tokens = list(TOKENIZER.sot_sequence_including_notimestamps) + TOKENIZER.encode(ref_text) + [TOKENIZER.eot]
                tokens = torch.tensor([tokens], device=DEVICE) # (1, L)
                
                input_tokens = tokens[:, :-1]
                target_tokens = tokens[:, 1:]
                
                logits = model.whisper.decoder(input_tokens, enc) # (1, L-1, Vocab)
                
                # --- Steering (Optional in training, but good to align) ---
                prior = model.steering.prior(hints)
                logits = model.steering.apply(logits, prior)
                
                # --- Loss ---
                loss = criterion(logits.view(-1, logits.shape[-1]), target_tokens.view(-1))
                
                # --- Backward ---
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                count += 1
                
                if count % 10 == 0:
                    print(f"  Step {count}, Loss: {loss.item():.4f}")
                    
            except Exception as e:
                print(f"  Error processing {audio_path}: {e}")
                continue
                
        avg_loss = total_loss / max(1, count)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
        
        # Save Checkpoint
        torch.save(model.state_dict(), f"ceef_model_epoch_{epoch+1}.pt")
        print("Model saved.")

if __name__ == "__main__":
    train()
