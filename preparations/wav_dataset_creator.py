import os
import pandas as pd
from pathlib import Path

def create_wav_dataset(folder_path, max_depth=2):
    """
    Scans a folder for .wav files up to specified nesting level and creates a pandas dataset.
    
    Args:
        folder_path (str): Path to the folder to scan
        max_depth (int): Maximum nesting level to search (default: 2)
    
    Returns:
        pd.DataFrame: Dataset with file paths and values derived from filenames
    """
    wav_files = []
    folder_path = Path(folder_path)
    
    def scan_directory(current_path, current_depth):
        if current_depth > max_depth:
            return
            
        try:
            for item in current_path.iterdir():
                if item.is_file() and item.suffix.lower() == '.wav':
                    # Extract value from filename (remove extension)
                    filename_value = item.stem
                    wav_files.append({
                        'file_path': str(item),
                        'filename': item.name,
                        'value': filename_value,
                        'depth': current_depth
                    })
                elif item.is_dir():
                    scan_directory(item, current_depth + 1)
        except PermissionError:
            print(f"Permission denied: {current_path}")
    
    # Start scanning from depth 0
    scan_directory(folder_path, 0)
    
    # Create DataFrame
    df = pd.DataFrame(wav_files)
    
    if df.empty:
        print("No .wav files found in the specified directory.")
        return pd.DataFrame(columns=['file_path', 'filename', 'value', 'depth'])
    
    print(f"Found {len(df)} .wav files")
    return df

# Example usage
if __name__ == "__main__":
    # Get input from user
    path = input("Enter the folder path: ")
    depth = int(input("Enter maximum nesting level (default 2): ") or 2)
    
    # Create dataset
    dataset = create_wav_dataset(path, depth)
    
    # Display results
    print("\nDataset created:")
    print(dataset.head())
    
    # Optionally save to CSV
    save_csv = input("\nSave to CSV? (y/n): ").lower() == 'y'
    if save_csv:
        output_file = "wav_dataset.csv"
        dataset.to_csv(output_file, index=False)
        print(f"Dataset saved to {output_file}")