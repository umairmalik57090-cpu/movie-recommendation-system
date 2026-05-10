"""
Recommendation Engine Module
Handles content-based movie recommendations using TF-IDF and cosine similarity
"""

import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RecommendationEngine:
    """Content-based movie recommendation engine"""
    
    def __init__(self, movies_df=None):
        """
        Initialize the recommendation engine
        
        Args:
            movies_df: DataFrame with movie data
        """
        self.movies_df = movies_df
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.similarity_matrix = None
        self.id_to_index = {}
        
    def train(self, features_column='combined_features'):
        """
        Train the recommendation engine
        
        Args:
            features_column: Column name containing combined features
        """
        print("Training recommendation engine...")
        
        # Create TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english'
        )
        
        # Fit and transform the features
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.movies_df[features_column].values
        )
        print(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        
        # Compute cosine similarity
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        self.id_to_index = pd.Series(self.movies_df.index, index=self.movies_df['id']).to_dict()
        print(f"Similarity matrix shape: {self.similarity_matrix.shape}")
        print("Training complete!")
        
        return self
    
    def recommend(self, movie_index, n_recommendations=5):
        """
        Get movie recommendations based on a given movie
        
        Args:
            movie_index: Index of the movie to base recommendations on
            n_recommendations: Number of recommendations to return
            
        Returns:
            DataFrame with recommended movies
        """
        if self.similarity_matrix is None:
            raise ValueError("Engine not trained. Call train() first.")
        
        if movie_index >= len(self.movies_df) or movie_index < 0:
            raise ValueError(f"Movie index {movie_index} out of range")
        
        # Get similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[movie_index]))
        
        # Sort by similarity (highest first)
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top similar movies (exclude the movie itself)
        sim_scores = sim_scores[1:n_recommendations+1]
        movie_indices = [i[0] for i in sim_scores]
        similarity_scores = [score[1] for score in sim_scores]
        
        # Get movie details
        recommendations = self.movies_df.iloc[movie_indices].copy()
        recommendations['similarity_score'] = similarity_scores
        
        return recommendations[['id', 'title', 'genres', 'vote_average', 'popularity', 'similarity_score']]
    
    def recommend_by_title(self, movie_title, n_recommendations=5):
        """
        Get recommendations by movie title
        
        Args:
            movie_title: Title of the movie
            n_recommendations: Number of recommendations to return
            
        Returns:
            DataFrame with recommended movies or None if movie not found
        """
        # Find movie index
        matching_movies = self.movies_df[
            self.movies_df['title'].str.lower() == movie_title.lower()
        ]
        
        if len(matching_movies) == 0:
            return None
        
        movie_index = matching_movies.index[0]
        return self.recommend(movie_index, n_recommendations)
    
    def get_movie_by_index(self, movie_index):
        """Get movie details by index"""
        if movie_index >= len(self.movies_df) or movie_index < 0:
            return None
        return self.movies_df.iloc[movie_index]
    
    def get_movie_by_id(self, movie_id):
        """Get movie details by TMDB movie id"""
        matching_movies = self.movies_df[self.movies_df['id'] == movie_id]
        if len(matching_movies) == 0:
            return None
        return matching_movies.iloc[0]
    
    def recommend_by_id(self, movie_id, n_recommendations=5):
        """Recommend movies using the TMDB movie id"""
        if self.id_to_index is None or movie_id not in self.id_to_index:
            raise ValueError(f"Movie id {movie_id} not found")
        return self.recommend(self.id_to_index[movie_id], n_recommendations)
    
    def get_movie_by_title(self, movie_title):
        """Get movie details by title"""
        matching_movies = self.movies_df[
            self.movies_df['title'].str.lower() == movie_title.lower()
        ]
        if len(matching_movies) == 0:
            return None
        return matching_movies.iloc[0]
    
    def search_movies(self, query, limit=10):
        """
        Search for movies by title
        
        Args:
            query: Search query
            limit: Maximum number of results
            
        Returns:
            DataFrame with matching movies
        """
        results = self.movies_df[
            self.movies_df['title'].str.contains(query, case=False, na=False)
        ].head(limit)
        
        return results[['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']]
    
    def get_all_movies(self, limit=100):
        """Get a sample of all movies"""
        return self.movies_df.head(limit)[['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']]
    
    def get_top_rated_movies(self, limit=20):
        """Get top-rated movies"""
        top_movies = self.movies_df.nlargest(limit, 'vote_average')
        return top_movies[['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']]
    
    def get_popular_movies(self, limit=20):
        """Get most popular movies"""
        popular_movies = self.movies_df.nlargest(limit, 'popularity')
        return popular_movies[['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']]
    
    def save_model(self, filepath):
        """Save the trained model to disk"""
        model_data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'similarity_matrix': self.similarity_matrix
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model from disk"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.similarity_matrix = model_data['similarity_matrix']
        print(f"Model loaded from {filepath}")
        return self
