import pandas as pd
import torch
from transformers import DistilBertTokenizer
from tqdm import tqdm
import os

def prepare_bert_data():
    print("Tokenizing text for DistilBERT...")
    try:
        train = pd.read_csv('data/train_data.csv', encoding='latin1').head(100000)
    except FileNotFoundError:
        print("Error: data/train_data.csv not found!")
        return

    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    texts = train['Text'].astype(str).tolist()
    labels = torch.tensor(train['Score'].values).float()

    batch_size = 1000
    all_input_ids = []
    all_attention_masks = []

    print(f"Tokenizing {len(texts)} rows in batches of {batch_size}...")

    # Tokenize text in batches to save memory
    for i in tqdm(range(0, len(texts), batch_size), desc="Tokenizing"):
        batch_texts = texts[i : i + batch_size]
        
        encodings = tokenizer(
            batch_texts,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        
        all_input_ids.append(encodings['input_ids'])
        all_attention_masks.append(encodings['attention_mask'])

    # Merge all batches into single tensors
    print("Merging tensors...")
    final_encodings = {
        'input_ids': torch.cat(all_input_ids, dim=0),
        'attention_mask': torch.cat(all_attention_masks, dim=0),
        'labels': labels
    }

    # Save the processed data
    os.makedirs('data', exist_ok=True)
    torch.save(final_encodings, 'data/bert_train_tensors.pt')
    print(f"Success! Saved 100k processed rows to data/bert_train_tensors.pt")

if __name__ == "__main__":
    prepare_bert_data()