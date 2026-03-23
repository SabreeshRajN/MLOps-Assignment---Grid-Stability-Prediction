# Sabreesh Raj N - 727823TUAM041
# Project Initialization Script

import pandas as pd
import os

def prepare_dataset():
    # 1. Handle the file naming
    input_file = "Data_for_UCI_named.csv" # The file you just downloaded/uploaded
    output_file = "grid_stability.csv"

    if os.path.exists(input_file):
        print(f"Found {input_file}. Preparing data...")
        df = pd.read_csv(input_file)
        
        # 2. Data Cleaning: Drop 'stab' to prevent data leakage 
        # (We only predict the 'stabf' category)
        if 'stab' in df.columns:
            df = df.drop(columns=['stab'])
            print("Dropped 'stab' column to prevent data leakage.")
        
        # 3. Save to root as the correct name
        df.to_csv(output_file, index=False)
        print(f"Dataset successfully saved as {output_file}")
    else:
        print(f"Error: {input_file} not found. Please ensure it is in the root folder.")

if __name__ == "__main__":
    prepare_dataset()