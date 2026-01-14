# src/dataloader.py
import pandas as pd
import re

class ComplaintPreprocessor:
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.target_products = [
            'Credit card', 
            'Personal loan', 
            'Savings account', 
            'Money transfer'
        ]

    def load_data(self, nrows=None):
        # Only load columns we actually need to save massive amounts of RAM
        useful_cols = ['Product', 'Consumer complaint narrative', 'Issue', 'Complaint ID']
        
        # Load only necessary rows and columns
        self.df = pd.read_csv(
            self.filepath, 
            nrows=nrows, 
            usecols=useful_cols,
            low_memory=False
        )
        return self.df

    def filter_and_clean(self):
        # 1. Filter Products
        mask = self.df['Product'].str.contains('|'.join(self.target_products), case=False, na=False)
        self.df = self.df[mask].copy() # Use .copy() to avoid SettingWithCopyWarning

        # 2. Remove rows without narratives
        self.df = self.df.dropna(subset=['Consumer complaint narrative'])

        # 3. Basic Cleaning
        def clean_text(text):
            text = text.lower()
            # Remove the redacted "XXXX" strings common in CFPB data
            text = re.sub(r'x+', '', text) 
            text = re.sub(r'[^a-z0-9\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text

        self.df['cleaned_narrative'] = self.df['Consumer complaint narrative'].apply(clean_text)
        return self.df