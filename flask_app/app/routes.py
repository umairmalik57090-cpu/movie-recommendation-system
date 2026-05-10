"""
Flask Routes and Views
Handles all HTTP routes for the movie recommendation system
"""

from flask import Blueprint, render_template, request, jsonify, current_app
from app.data_preprocessing import DataPreprocessor
from app.recommendation_engine import RecommendationEngine
import os
from pathlib import Path

# Create blueprint
main_bp = Blueprint('main', __name__)

# Global variables for model
recommendation_engine = None
movies_data = None

def initialize_model():
    """Initialize the recommendation engine and load data"""
    global recommendation_engine, movies_data
    
    if recommendation_engine is not None:
        return
    
    print("Initializing recommendation engine...")
    
    # Get paths to CSV files
    base_path = Path(__file__).parent.parent.parent
    movies_csv = base_path / 'tmdb_5000_movies.csv'
    credits_csv = base_path / 'tmdb_5000_credits.csv'
    
    # Preprocess data
    preprocessor = DataPreprocessor(str(movies_csv), str(credits_csv))
    movies_data = preprocessor.preprocess()
    
    # Create and train recommendation engine
    recommendation_engine = RecommendationEngine(movies_data)
    recommendation_engine.train()
    
    print("Recommendation engine initialized!")


@main_bp.route('/')
def home():
    """Home page route"""
    initialize_model()
    
    # Get featured movies (top-rated)
    top_movies = recommendation_engine.get_top_rated_movies(limit=10)
    top_movies_list = top_movies.to_dict('records')
    
    return render_template('index.html', featured_movies=top_movies_list)


@main_bp.route('/movies')
def movies():
    """Browse all movies page"""
    initialize_model()
    
    page = request.args.get('page', 1, type=int)
    per_page = 20
    
    all_movies = recommendation_engine.movies_df
    total = len(all_movies)
    start = (page - 1) * per_page
    end = start + per_page
    
    movies_list = all_movies.iloc[start:end][['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']].to_dict('records')
    total_pages = (total + per_page - 1) // per_page
    
    return render_template('movies.html', movies=movies_list, page=page, total_pages=total_pages)


@main_bp.route('/movie/<int:movie_id>')
def movie_detail(movie_id):
    """Movie detail page with recommendations"""
    initialize_model()
    
    try:
        # Get movie details
        movie = recommendation_engine.get_movie_by_id(movie_id)
        if movie is None:
            return render_template('error.html', message='Movie not found'), 404
        
        # Get recommendations
        recommendations = recommendation_engine.recommend_by_id(movie_id, n_recommendations=8)
        recommendations_list = recommendations.to_dict('records')
        
        movie_dict = movie.to_dict()
        
        return render_template('movie_detail.html', movie=movie_dict, recommendations=recommendations_list)
    except Exception as e:
        return render_template('error.html', message=str(e)), 500


@main_bp.route('/api/search', methods=['GET'])
def api_search():
    """API endpoint for searching movies"""
    initialize_model()
    
    query = request.args.get('q', '', type=str)
    limit = request.args.get('limit', 10, type=int)
    
    if len(query) < 2:
        return jsonify({'error': 'Query too short'}), 400
    
    results = recommendation_engine.search_movies(query, limit=limit)
    
    return jsonify(results.to_dict('records'))


@main_bp.route('/api/recommend', methods=['GET'])
def api_recommend():
    """API endpoint for getting recommendations"""
    initialize_model()
    
    movie_id = request.args.get('movie_id', None, type=int)
    n = request.args.get('n', 5, type=int)
    
    if movie_id is None:
        return jsonify({'error': 'movie_id parameter required'}), 400
    
    try:
        recommendations = recommendation_engine.recommend_by_id(movie_id, n_recommendations=n)
        return jsonify(recommendations.to_dict('records'))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400


@main_bp.route('/api/movie/<int:movie_id>')
def api_movie_detail(movie_id):
    """API endpoint for movie details"""
    initialize_model()
    
    try:
        movie = recommendation_engine.get_movie_by_id(movie_id)
        if movie is None:
            return jsonify({'error': 'Movie not found'}), 404
        return jsonify(movie.to_dict())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@main_bp.route('/api/popular', methods=['GET'])
def api_popular():
    """API endpoint for popular movies"""
    initialize_model()
    
    limit = request.args.get('limit', 20, type=int)
    popular = recommendation_engine.get_popular_movies(limit=limit)
    
    return jsonify(popular.to_dict('records'))


@main_bp.route('/api/top-rated', methods=['GET'])
def api_top_rated():
    """API endpoint for top-rated movies"""
    initialize_model()
    
    limit = request.args.get('limit', 20, type=int)
    top_rated = recommendation_engine.get_top_rated_movies(limit=limit)
    
    return jsonify(top_rated.to_dict('records'))


@main_bp.route('/about')
def about():
    """About page"""
    return render_template('about.html')


@main_bp.route('/stats')
def stats():
    """Statistics page"""
    initialize_model()
    
    stats_data = {
        'total_movies': len(recommendation_engine.movies_df),
        'avg_rating': float(recommendation_engine.movies_df['vote_average'].mean()),
        'avg_popularity': float(recommendation_engine.movies_df['popularity'].mean()),
        'movies_with_votes': int(recommendation_engine.movies_df['vote_count'].gt(0).sum()),
    }
    
    return render_template('stats.html', stats=stats_data)


@main_bp.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return render_template('error.html', message='Page not found'), 404


@main_bp.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return render_template('error.html', message='Internal server error'), 500
