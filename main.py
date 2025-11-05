import dotenv,os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
dotenv.load_dotenv()    

csv=os.getenv("emotion_prediction")

# 1. Define a fixed length for all sequences.
# Let's say 4 seconds. TESS files are ~2.5s, so this is safe.
# 4s * 22050Hz / 512 hop_length = ~172 frames. Let's use 175.
MAX_PAD_LEN = 175 

def extract_features(file_path):
    """
    Extracts the full MFCC sequence and pads/truncates 
    it to a fixed length (MAX_PAD_LEN).
    """
    try:
        audio, sample_rate = librosa.load(file_path, sr=None) 
        
        # 2. Extract MFCCs
        # This time, we get the full (40, 172) matrix
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        
        # 3. Pad or truncate
        if mfccs.shape[1] > MAX_PAD_LEN:
            # Truncate (cut off) the end
            mfccs = mfccs[:, :MAX_PAD_LEN]
        else:
            # Pad with 0s
            pad_width = MAX_PAD_LEN - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
            
        return mfccs
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def process_dataset():
    # Load the CSV dataset
    dataset_path = r".\preparations\wav_dataset.csv"
    df = pd.read_csv(dataset_path)
    print(df.columns)
    
    results = []
    n=0
    for index, row in tqdm(df.iterrows()):
        file_path = row['file_path']
        # Extract age and emotion from filename
        filename = row['filename'].split('.')[0]
        parts = filename.split('_')
        age = 'old' if 'OAF' in parts else 'young'
        emotion = parts[2]
        
        # Extract features
        features = extract_features(file_path)
        
        if features is not None:
            results.append({
                'filepath':file_path,
                'age': age,
                'emotion': emotion,
                'features': features.tolist()
            })
        else:
            print(f"Failed to process: {filename}")
    
    # Create DataFrame and save
    results_df = pd.DataFrame(results)
    results_df.to_csv('processed_features.csv', index=False)
    print(f"Saved {len(results)} processed files to processed_features.csv")

if __name__ == "__main__":
    process_dataset()