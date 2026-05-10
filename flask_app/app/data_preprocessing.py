"""
Data Preprocessing Module for Movie Recommendation System
Handles loading, cleaning, and preprocessing of movie data
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path


class DataPreprocessor:
    """Class to handle data preprocessing for movies dataset"""
    
    def __init__(self, movies_csv_path, credits_csv_path):
        """
        Initialize the data preprocessor
        
        Args:
            movies_csv_path: Path to movies CSV file
            credits_csv_path: Path to credits CSV file
        """
        self.movies_csv_path = movies_csv_path
        self.credits_csv_path = credits_csv_path
        self.movies_data = None
        self.movies_df = None
        self.credits_df = None
        
    def load_data(self):
        """Load CSV files"""
        print("Loading data...")
        self.movies_df = pd.read_csv(self.movies_csv_path)
        self.credits_df = pd.read_csv(self.credits_csv_path)
        print(f"Movies shape: {self.movies_df.shape}")
        print(f"Credits shape: {self.credits_df.shape}")
        return self
    
    def merge_data(self):
        """Merge movies and credits datasets"""
        print("Merging datasets...")
        self.movies_data = self.movies_df.merge(
            self.credits_df, 
            left_on='id', 
            right_on='movie_id', 
            how='inner'
        )
        print(f"Merged dataset shape: {self.movies_data.shape}")
        return self
    
    def remove_duplicates(self):
        """Remove duplicate entries"""
        print("Removing duplicates...")
        initial_count = len(self.movies_data)
        self.movies_data = self.movies_data.drop_duplicates()
        print(f"Removed {initial_count - len(self.movies_data)} duplicate rows")
        return self
    
    def clean_missing_values(self):
        """Handle missing values"""
        print("Cleaning missing values...")
        self.movies_data['overview'] = self.movies_data['overview'].fillna('')
        self.movies_data = self.movies_data[
            (self.movies_data['budget'] != 0) | (self.movies_data['revenue'] != 0)
        ]
        return self
    
    def drop_unnecessary_columns(self):
        """Drop columns not needed for recommendation"""
        print("Dropping unnecessary columns...")
        columns_to_drop = ['homepage', 'original_language', 'original_title', 'movie_id']
        self.movies_data = self.movies_data.drop(columns=columns_to_drop, errors='ignore')
        return self
    
    def extract_json_features(self):
        """Extract features from JSON columns"""
        print("Extracting JSON features...")
        
        def extract_names(x):
            """Extract names from JSON string"""
            if isinstance(x, str):
                try:
                    data = json.loads(x.replace("'", '"'))
                    return ' '.join([item['name'] for item in data])
                except:
                    return ''
            return ''
        
        self.movies_data['genres'] = self.movies_data['genres'].apply(extract_names)
        self.movies_data['keywords'] = self.movies_data['keywords'].apply(extract_names)
        self.movies_data['cast'] = self.movies_data['cast'].apply(extract_names)
        self.movies_data['crew'] = self.movies_data['crew'].apply(extract_names)
        
        return self
    
    def create_combined_features(self):
        """Create combined feature vector for recommendations"""
        print("Creating combined features...")
        self.movies_data['combined_features'] = (
            self.movies_data['genres'] + ' ' + 
            self.movies_data['keywords'] + ' ' + 
            self.movies_data['cast'] + ' ' + 
            self.movies_data['overview']
        )
        return self
    
    def process_dates(self):
        """Process date columns"""
        print("Processing date columns...")
        self.movies_data['release_date'] = pd.to_datetime(
            self.movies_data['release_date'], 
            errors='coerce'
        )
        self.movies_data['release_year'] = self.movies_data['release_date'].dt.year
        return self
    
    def filter_empty_features(self):
        """Remove rows with empty combined features"""
        print("Filtering empty features...")
        initial_count = len(self.movies_data)
        self.movies_data = self.movies_data[
            self.movies_data['combined_features'].str.len() > 0
        ].copy()
        self.movies_data = self.movies_data.reset_index(drop=True)
        print(f"Removed {initial_count - len(self.movies_data)} rows with empty features")
        return self
    
    def preprocess(self):
        """Run complete preprocessing pipeline"""
        print("Starting preprocessing pipeline...")
        self.load_data()
        self.merge_data()
        self.remove_duplicates()
        self.clean_missing_values()
        self.drop_unnecessary_columns()
        self.extract_json_features()
        self.create_combined_features()
        self.process_dates()
        self.filter_empty_features()
        print("Preprocessing complete!")
        return self.movies_data
    
    def get_movies_dataframe(self):
        """Return the processed movies dataframe"""
        return self.movies_data
