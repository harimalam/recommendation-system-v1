import pandas as pd
import json
import gc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def run_common_preprocessing(file_path='./data/interactions_1L.csv'):
    print("Starting Common Preprocessing...")

    try:
        df = pd.read_csv(file_path, nrows=100000, encoding='latin1')
    except FileNotFoundError:
        print(f"Error: {file_path} not found in current directory.")
        return

    df = df[['UserId', 'ProductId', 'Score', 'Text']].dropna()

    user_enc = LabelEncoder()
    item_enc = LabelEncoder()

    # Label Encoding
    df['user_idx'] = user_enc.fit_transform(df['UserId'])
    df['item_idx'] = item_enc.fit_transform(df['ProductId'])

    metadata = {
        "num_users": int(df['user_idx'].nunique()),
        "num_items": int(df['item_idx'].nunique()),
        "total_samples": len(df)
    }

    with open('data/metadata.json', 'w') as f:
        json.dump(metadata, f)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    train_df.to_csv('data/train_data.csv', index=False)
    test_df.to_csv('data/test_data.csv', index=False)

    print(f"Preprocessing Done! Saved to /data/")
    gc.collect() # Free up memory

if __name__ == "__main__":
    run_common_preprocessing()