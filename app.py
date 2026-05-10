
import os
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template_string, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ========== CONFIGURATION ==========

MOVIES_CSV = 'tmdb_5000_movies.csv'
CREDITS_CSV = 'tmdb_5000_credits.csv'

# ========== DATA PREPROCESSING ==========
import ast

def extract_names(x):
    if isinstance(x, str):
        try:
            data = ast.literal_eval(x)
            return ' '.join([item['name'] for item in data])
        except:
            return ''
    return ''

def preprocess_data():
    movies = pd.read_csv(MOVIES_CSV)
    credits = pd.read_csv(CREDITS_CSV).drop(columns=['title'])
    df = movies.merge(credits, left_on='id', right_on='movie_id', how='inner')
    df = df.drop_duplicates()
    df['overview'] = df['overview'].fillna('')
    df = df[(df['budget'] != 0) | (df['revenue'] != 0)]
    columns_to_drop = ['homepage', 'original_language', 'original_title', 'movie_id']
    df = df.drop(columns=columns_to_drop, errors='ignore')
    for col in ['genres', 'keywords', 'cast', 'crew']:
        df[col] = df[col].apply(extract_names)
    df['combined_features'] = (
        df['genres'] + ' ' + df['keywords'] + ' ' + df['cast'] + ' ' + df['overview']
    )
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df['release_year'] = df['release_date'].dt.year.fillna(0).astype(int)
    df = df[df['combined_features'].str.len() > 0].reset_index(drop=True)
    df['df_index'] = df.index
    return df

# ========== MODEL TRAINING ==========
def train_model(df):
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    similarity = cosine_similarity(tfidf_matrix)
    
    # 2. Success Predictor (Random Forest)
    from sklearn.ensemble import RandomForestClassifier
    df_rf = df[(df['budget'] > 0) & (df['revenue'] > 0)].copy()
    if len(df_rf) > 0:
        df_rf['is_hit'] = (df_rf['revenue'] > df_rf['budget']).astype(int)
        X_rf = df_rf[['budget', 'popularity', 'release_year']].fillna(0)
        y_rf = df_rf['is_hit']
        rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_model.fit(X_rf, y_rf)
    else:
        rf_model = None
        
    # 3. Trend Forecasting (Linear Regression)
    from sklearn.linear_model import LinearRegression
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)
    trend_data = []
    for _, row in df.iterrows():
        year = row['release_year']
        if year > 0:
            for g in str(row['genres']).split():
                if g: trend_data.append({'year': year, 'genre': g})
    df_trends = pd.DataFrame(trend_data)
    trend_models = {}
    if not df_trends.empty:
        top_g = df_trends['genre'].value_counts().head(5).index
        for g in top_g:
            g_counts = df_trends[df_trends['genre'] == g].groupby('year').size().reset_index(name='count')
            g_counts = g_counts[g_counts['year'] >= 2000]
            if len(g_counts) > 2:
                X_lr = g_counts[['year']]
                y_lr = g_counts['count']
                lr = LinearRegression()
                lr.fit(X_lr, y_lr)
                next_year = int(g_counts['year'].max()) + 1
                pred = lr.predict([[next_year]])[0]
                current = g_counts['count'].iloc[-1]
                pct_change = ((pred - current) / current) * 100 if current > 0 else 0
                trend_models[g] = pct_change
                
    return tfidf, similarity, rf_model, trend_models

# ========== FLASK APP ==========
app = Flask(__name__)
user_ratings = {}

# Load and preprocess data at startup
data = preprocess_data()
tfidf_vectorizer, similarity_matrix, success_model, trend_forecasts = train_model(data)

# ========== ROUTES ==========
@app.route('/')
def home():
    featured = data.nlargest(10, 'vote_average')[['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']]
    return render_template_string(HOME_TEMPLATE, featured_movies=featured.to_dict('records'))

@app.route('/movies')
def movies():
    page = int(request.args.get('page', 1))
    genre_filter = request.args.get('genre', '')
    per_page = 20
    start = (page - 1) * per_page
    end = start + per_page
    filtered_data = data
    if genre_filter:
        filtered_data = data[data['genres'].str.contains(genre_filter, case=False, na=False)]
    movies_list = filtered_data.iloc[start:end][['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']].to_dict('records')
    total_pages = (max(1, len(filtered_data)) + per_page - 1) // per_page
    return render_template_string(MOVIES_TEMPLATE, movies=movies_list, page=page, total_pages=total_pages, genre=genre_filter)

@app.route('/movie/<int:movie_id>')
def movie_detail(movie_id):
    movie_rows = data[data['id'] == movie_id]
    if movie_rows.empty:
        return render_template_string(ERROR_TEMPLATE, message='Movie not found'), 404
    movie = movie_rows.iloc[0].to_dict()
    
    success_prob = None
    if success_model:
        X_test = pd.DataFrame([{
            'budget': movie['budget'], 
            'popularity': movie['popularity'], 
            'release_year': movie['release_year']
        }])
        try:
            success_prob = int(success_model.predict_proba(X_test)[0][1] * 100)
        except Exception as e:
            pass
    movie['success_prob'] = success_prob
    movie['user_rating'] = user_ratings.get(movie_id, 0)
    
    recs = recommend_movies(movie['df_index'], 8)
    return render_template_string(MOVIE_DETAIL_TEMPLATE, movie=movie, recommendations=recs)

@app.route('/api/search')
def api_search():
    query = request.args.get('q', '')
    if len(query) < 2:
        return jsonify({'error': 'Query too short'}), 400
        
    results = data[data['title'].str.contains(query, case=False, na=False)]
    import difflib
    if results.empty:
        all_titles = data['title'].dropna().tolist()
        matches = difflib.get_close_matches(query, all_titles, n=10, cutoff=0.5)
        if matches:
            results = data[data['title'].isin(matches)]
            
    return jsonify(results.head(10)[['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']].to_dict('records'))

@app.route('/api/rate', methods=['POST'])
def api_rate():
    data_req = request.json
    movie_id = int(data_req.get('movie_id', -1))
    rating = int(data_req.get('rating', 0))
    if movie_id > 0 and 1 <= rating <= 5:
        user_ratings[movie_id] = rating
        return jsonify({'status': 'success', 'movie_id': movie_id, 'rating': rating})
    return jsonify({'error': 'Invalid data'}), 400

@app.route('/api/recommend')
def api_recommend():
    movie_id = int(request.args.get('movie_id', -1))
    movie_rows = data[data['id'] == movie_id]
    if movie_rows.empty:
        return jsonify({'error': 'Invalid movie_id'}), 400
    recs = recommend_movies(movie_rows.iloc[0]['df_index'], int(request.args.get('n', 5)))
    return jsonify(recs)

@app.route('/stats')
def stats():
    from collections import Counter
    all_genres = []
    for g_str in data['genres'].dropna():
        all_genres.extend(g_str.split())
    genre_counts = Counter(all_genres)
    top_genres = dict(genre_counts.most_common(6))
    
    stats_data = {
        'total_movies': len(data),
        'avg_rating': float(data['vote_average'].mean()),
        'avg_popularity': float(data['popularity'].mean()),
        'movies_with_votes': int(data['vote_count'].gt(0).sum()),
        'chart_labels': list(top_genres.keys()),
        'chart_values': list(top_genres.values()),
        'trends': trend_forecasts
    }
    return render_template_string(STATS_TEMPLATE, stats=stats_data)

@app.errorhandler(404)
def not_found(e):
    return render_template_string(ERROR_TEMPLATE, message='Page not found'), 404

# ========== RECOMMENDATION FUNCTION ==========
def recommend_movies(movie_index, n=5):
    sim_scores = list(enumerate(similarity_matrix[movie_index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    indices = [i[0] for i in sim_scores]
    recs = data.iloc[indices][['id', 'title', 'genres', 'vote_average', 'popularity', 'release_year']].copy()
    recs['similarity_score'] = [score[1] for score in sim_scores]
    recs['predicted_rating'] = [min(5.0, round(3.0 + (score[1] * 4.0), 1)) for score in sim_scores]
    recs['enjoyment_prob'] = [min(99, int(65 + (score[1] * 100))) for score in sim_scores]
    return recs.to_dict('records')

# ========== TEMPLATES ==========#
BASE_CSS = '''
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    :root {
        --bg-color: #0f172a;
        --card-bg: #1e293b;
        --text-main: #f8fafc;
        --text-muted: #94a3b8;
        --accent: #3b82f6;
        --accent-hover: #60a5fa;
        --star: #fbbf24;
    }
    body {
        font-family: 'Inter', sans-serif;
        background-color: var(--bg-color);
        color: var(--text-main);
        margin: 0;
        padding: 0;
        line-height: 1.6;
    }
    .container {
        max-width: 1200px;
        margin: 0 auto;
        padding: 2rem;
    }
    header {
        text-align: center;
        margin-bottom: 3rem;
        animation: fadeIn 1s ease-out;
    }
    h1 {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(to right, #3b82f6, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .nav-links {
        display: flex;
        justify-content: center;
        gap: 1.5rem;
        margin-top: 1rem;
    }
    a {
        color: var(--accent);
        text-decoration: none;
        font-weight: 600;
        transition: color 0.3s;
    }
    a:hover {
        color: var(--accent-hover);
    }
    .movie-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
        gap: 2rem;
    }
    .movie-card {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s, box-shadow 0.3s;
        display: flex;
        flex-direction: column;
        border: 1px solid rgba(255,255,255,0.05);
    }
    .movie-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
    }
    .movie-title {
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        color: var(--text-main);
    }
    .movie-meta {
        font-size: 0.875rem;
        color: var(--text-muted);
        margin-bottom: 1rem;
    }
    .movie-rating {
        margin-top: auto;
        display: flex;
        align-items: center;
        font-weight: 600;
    }
    .star { color: var(--star); margin-right: 0.25rem; }
    .btn {
        display: inline-block;
        background: var(--accent);
        color: #fff;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        text-align: center;
        margin-top: 1rem;
        transition: background 0.3s;
    }
    .btn:hover {
        background: var(--accent-hover);
        color: #fff;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stats-card {
        background: var(--card-bg);
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stats-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: var(--accent);
    }
    .pagination {
        display: flex;
        justify-content: center;
        gap: 1rem;
        margin-top: 3rem;
        align-items: center;
    }
    .badge {
        background: rgba(59, 130, 246, 0.1);
        color: var(--accent);
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        font-size: 0.75rem;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
        display: inline-block;
    }
    .detail-container {
        background: var(--card-bg);
        padding: 3rem;
        border-radius: 16px;
        margin-bottom: 3rem;
    }
    .match-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 0.25rem 0.75rem;
        border-radius: 50px;
        font-size: 0.875rem;
        font-weight: 800;
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.2);
        margin-bottom: 0.5rem;
    }
    .search-container {
        position: relative;
        max-width: 600px;
        margin: 0 auto 2rem auto;
    }
    .search-input {
        width: 100%;
        padding: 1rem 1.5rem;
        font-size: 1.1rem;
        border-radius: 50px;
        border: 2px solid var(--card-bg);
        background: var(--card-bg);
        color: var(--text-main);
        outline: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .search-input:focus {
        border-color: var(--accent);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
        background: var(--bg-color);
    }
    .search-results {
        position: absolute;
        top: 100%;
        left: 0;
        right: 0;
        background: var(--card-bg);
        border-radius: 12px;
        margin-top: 0.5rem;
        box-shadow: 0 10px 25px rgba(0,0,0,0.5);
        z-index: 50;
        overflow: hidden;
        display: none;
        border: 1px solid rgba(255,255,255,0.05);
    }
    .search-result-item {
        padding: 1rem 1.5rem;
        display: block;
        color: var(--text-main);
        text-decoration: none;
        border-bottom: 1px solid rgba(255,255,255,0.05);
        transition: background 0.2s;
    }
    .search-result-item:hover {
        background: rgba(255,255,255,0.05);
        color: var(--accent-hover);
    }
    .mood-container {
        display: flex;
        justify-content: center;
        gap: 1rem;
        margin-bottom: 3rem;
        flex-wrap: wrap;
    }
    .mood-btn {
        background: var(--card-bg);
        border: 1px solid rgba(255,255,255,0.1);
        padding: 0.75rem 1.5rem;
        border-radius: 50px;
        font-size: 1.1rem;
        color: var(--text-main);
        text-decoration: none;
        transition: all 0.3s;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .mood-btn:hover {
        transform: translateY(-3px);
        background: var(--accent);
        border-color: var(--accent);
        box-shadow: 0 5px 15px rgba(59, 130, 246, 0.3);
    }
    .rating-stars {
        display: inline-flex;
        flex-direction: row-reverse;
        font-size: 2.5rem;
        cursor: pointer;
    }
    .rating-stars input { display: none; }
    .rating-stars label { color: var(--card-bg); transition: color 0.2s; margin-right: 0.25rem;}
    .rating-stars label:hover,
    .rating-stars label:hover ~ label,
    .rating-stars input:checked ~ label { color: var(--star); }
</style>
'''

BASE_JS = '''
<script>
let searchTimeout = null;
function handleSearch(e) {
    clearTimeout(searchTimeout);
    const query = e.target.value;
    const resultsDiv = document.getElementById('searchResults');
    if(!resultsDiv) return;
    if(query.length < 2) {
        resultsDiv.style.display = 'none';
        return;
    }
    searchTimeout = setTimeout(() => {
        fetch('/api/search?q=' + encodeURIComponent(query))
        .then(res => res.json())
        .then(data => {
            if(data.error || data.length === 0) {
                resultsDiv.style.display = 'none';
                return;
            }
            resultsDiv.innerHTML = data.map(m => 
                `<a href="/movie/${m.id}" class="search-result-item">
                    <strong>${m.title}</strong> <span style="color:var(--text-muted);font-size:0.9em">(${m.release_year})</span>
                </a>`
            ).join('');
            resultsDiv.style.display = 'block';
        });
    }, 300);
}
document.addEventListener('click', e => {
    if(!e.target.closest('.search-container')) {
        const r = document.getElementById('searchResults');
        if(r) r.style.display = 'none';
    }
});
</script>
'''

HOME_TEMPLATE = BASE_CSS + '''
<!DOCTYPE html>
<html><head><title>Movie Recommendation System</title></head><body>
<div class="container">
    <header>
        <h1>Movie Matcher AI</h1>
        <p style="color: var(--text-muted); font-size: 1.2rem;">Discover your next favorite film</p>
        <div class="nav-links">
            <a href="/movies">Browse All</a>
            <a href="/stats">Statistics</a>
        </div>
    </header>
    
    <div class="search-container">
        <input type="text" class="search-input" placeholder="Search for movies..." oninput="handleSearch(event)">
        <div class="search-results" id="searchResults"></div>
    </div>
    
    <div class="mood-container">
        <a href="/movies?genre=Action" class="mood-btn">🍿 Action</a>
        <a href="/movies?genre=Drama" class="mood-btn">😭 Drama</a>
        <a href="/movies?genre=Comedy" class="mood-btn">🤡 Comedy</a>
        <a href="/movies?genre=Horror" class="mood-btn">😱 Horror</a>
        <a href="/movies?genre=Romance" class="mood-btn">💖 Romance</a>
    </div>
    
    <h2 style="margin-bottom: 2rem; border-left: 4px solid var(--accent); padding-left: 1rem;">Top Rated Masterpieces</h2>
    
    <div class="movie-grid">
    {% for movie in featured_movies %}
        <div class="movie-card">
            <div class="movie-title">{{ movie.title }}</div>
            <div class="movie-meta">{{ movie.release_year }} • Popularity: {{ movie.popularity|round(1) }}</div>
            <div>
                {% for genre in movie.genres.split(' ')[:3] %}
                    {% if genre %}<span class="badge">{{ genre }}</span>{% endif %}
                {% endfor %}
            </div>
            <div class="movie-rating">
                <span class="star">★</span> {{ movie.vote_average }}/10
            </div>
            <a href="/movie/{{ movie.id }}" class="btn">View Details</a>
        </div>
    {% endfor %}
    </div>
</div>
''' + BASE_JS + '''
</body></html>
'''

MOVIES_TEMPLATE = BASE_CSS + '''
<!DOCTYPE html>
<html><head><title>Browse Movies</title></head><body>
<div class="container">
    <header>
        <h1>{% if genre %}{{ genre }} Movies{% else %}Browse Movies{% endif %}</h1>
        <div class="nav-links">
            <a href="/">Home</a>
            <a href="/stats">Statistics</a>
        </div>
    </header>
    
    <div class="search-container">
        <input type="text" class="search-input" placeholder="Search for movies..." oninput="handleSearch(event)">
        <div class="search-results" id="searchResults"></div>
    </div>
    
    <div class="movie-grid">
    {% for movie in movies %}
        <div class="movie-card">
            <div class="movie-title">{{ movie.title }}</div>
            <div class="movie-meta">{{ movie.release_year }}</div>
            <div>
                {% for genre in movie.genres.split(' ')[:3] %}
                    {% if genre %}<span class="badge">{{ genre }}</span>{% endif %}
                {% endfor %}
            </div>
            <div class="movie-rating">
                <span class="star">★</span> {{ movie.vote_average }}/10
            </div>
            <a href="/movie/{{ movie.id }}" class="btn">View Details</a>
        </div>
    {% endfor %}
    </div>
    
    <div class="pagination">
        {% if page > 1 %}<a href="/movies?page={{ page-1 }}{% if genre %}&genre={{ genre }}{% endif %}" class="btn">← Previous</a>{% endif %}
        <span>Page {{ page }} of {{ total_pages }}</span>
        {% if page < total_pages %}<a href="/movies?page={{ page+1 }}{% if genre %}&genre={{ genre }}{% endif %}" class="btn">Next →</a>{% endif %}
    </div>
</div>
''' + BASE_JS + '''
</body></html>
'''

MOVIE_DETAIL_TEMPLATE = BASE_CSS + '''
<!DOCTYPE html>
<html><head><title>{{ movie.title }}</title></head><body>
<div class="container">
    <div class="nav-links" style="justify-content: flex-start; margin-bottom: 2rem;">
        <a href="/">← Home</a>
        <a href="/movies">Browse Movies</a>
    </div>
    
    <div class="detail-container">
        <h1 style="text-align: left; margin-bottom: 0.5rem;">{{ movie.title }} ({{ movie.release_year }})</h1>
        <div style="display: flex; gap: 2rem; margin-bottom: 2rem; color: var(--text-muted);">
            <div><span class="star">★</span> <strong style="color:var(--text-main)">{{ movie.vote_average }}</strong>/10</div>
            <div>Popularity: <strong style="color:var(--text-main)">{{ movie.popularity|round(1) }}</strong></div>
        </div>
        
        <div style="margin-bottom: 2rem;">
            {% for genre in movie.genres.split(' ') %}
                {% if genre %}<span class="badge" style="font-size: 1rem;">{{ genre }}</span>{% endif %}
            {% endfor %}
        </div>
        
        {% if movie.success_prob is not none %}
        <div style="margin-bottom: 2rem; background: rgba(59, 130, 246, 0.1); padding: 1.5rem; border-radius: 12px; border: 1px solid rgba(59, 130, 246, 0.3);">
            <div style="font-size: 1.2rem; font-weight: 800; color: var(--accent); margin-bottom: 0.5rem;">📈 Success Predictor</div>
            <p style="margin: 0; color: var(--text-main);">Based on Random Forest analysis of budget, popularity, and release date, this movie has an <strong>{{ movie.success_prob }}% probability</strong> of being a Box Office Blockbuster.</p>
        </div>
        {% endif %}
        
        <div style="margin-bottom: 2rem; background: rgba(255,255,255,0.05); padding: 1.5rem; border-radius: 12px; display: flex; flex-direction: column; align-items: flex-start; border: 1px solid rgba(255,255,255,0.1);">
            <h3 style="margin-bottom: 0.5rem; color: var(--accent);">Your Rating</h3>
            <div class="rating-stars" id="starRating">
                <input type="radio" name="rating" id="star5" value="5" {% if movie.user_rating == 5 %}checked{% endif %}><label for="star5">★</label>
                <input type="radio" name="rating" id="star4" value="4" {% if movie.user_rating == 4 %}checked{% endif %}><label for="star4">★</label>
                <input type="radio" name="rating" id="star3" value="3" {% if movie.user_rating == 3 %}checked{% endif %}><label for="star3">★</label>
                <input type="radio" name="rating" id="star2" value="2" {% if movie.user_rating == 2 %}checked{% endif %}><label for="star2">★</label>
                <input type="radio" name="rating" id="star1" value="1" {% if movie.user_rating == 1 %}checked{% endif %}><label for="star1">★</label>
            </div>
            <div id="ratingMessage" style="color: #10b981; font-weight: bold; margin-top: 0.5rem; display: {% if movie.user_rating %}block{% else %}none{% endif %};">
                Thanks for rating! ({{ movie.user_rating }}/5)
            </div>
        </div>
        
        <h3 style="margin-bottom: 1rem; color: var(--accent);">Overview</h3>
        <p style="font-size: 1.1rem; line-height: 1.8; margin-bottom: 2rem;">{{ movie.overview }}</p>
        
        {% if movie.cast %}
        <h3 style="margin-bottom: 1rem; color: var(--accent);">Top Cast</h3>
        <p style="color: var(--text-muted);">{{ movie.cast }}</p>
        {% endif %}
    </div>
    
    <h2 style="margin-bottom: 2rem; border-left: 4px solid var(--accent); padding-left: 1rem;">The Prediction Brain 🧠</h2>
    
    <div class="movie-grid">
    {% for rec in recommendations %}
        <div class="movie-card">
            <div class="movie-title">{{ rec.title }}</div>
            <div class="match-badge">{{ (rec.similarity_score*100)|round(0) }}% Match</div>
            
            <div style="font-size: 0.95rem; color: #10b981; font-weight: 700; margin-bottom: 0.5rem; background: rgba(16, 185, 129, 0.1); padding: 0.5rem; border-radius: 6px; border-left: 2px solid #10b981;">
                🤖 There is an {{ rec.enjoyment_prob }}% probability that you will enjoy this.
            </div>
            
            <div style="font-size: 0.95rem; color: #f59e0b; font-weight: 600; margin-bottom: 0.5rem;">
                🔮 Predicted Rating: {{ rec.predicted_rating }}/5
            </div>
            <div class="movie-meta">{{ rec.release_year }}</div>
            <div class="movie-rating">
                <span class="star">★</span> {{ rec.vote_average }}/10
            </div>
            <a href="/movie/{{ rec.id }}" class="btn">View Details</a>
        </div>
    {% endfor %}
    </div>
</div>
''' + BASE_JS + '''
<script>
document.querySelectorAll('.rating-stars input').forEach(radio => {
    radio.addEventListener('change', function() {
        const rating = this.value;
        const movieId = {{ movie.id }};
        fetch('/api/rate', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({movie_id: movieId, rating: rating})
        })
        .then(res => res.json())
        .then(data => {
            if(data.status === 'success') {
                const msg = document.getElementById('ratingMessage');
                msg.innerHTML = `Thanks for rating! (${rating}/5)`;
                msg.style.display = 'block';
            }
        });
    });
});
</script>
</body></html>
'''

STATS_TEMPLATE = BASE_CSS + '''
<!DOCTYPE html>
<html><head><title>Dataset Statistics</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head><body>
<div class="container">
    <header>
        <h1>Dataset Insights</h1>
        <div class="nav-links">
            <a href="/">Home</a>
            <a href="/movies">Browse Movies</a>
        </div>
    </header>
    
    <div class="movie-grid" style="grid-template-columns: repeat(2, 1fr); margin-bottom: 3rem;">
        <div class="stats-card">
            <div class="stats-value">{{ stats.total_movies }}</div>
            <div style="color: var(--text-muted); margin-top: 1rem;">Total Movies</div>
        </div>
        <div class="stats-card">
            <div class="stats-value">{{ stats.avg_rating|round(2) }}</div>
            <div style="color: var(--text-muted); margin-top: 1rem;">Average Rating</div>
        </div>
        <div class="stats-card">
            <div class="stats-value">{{ stats.avg_popularity|round(2) }}</div>
            <div style="color: var(--text-muted); margin-top: 1rem;">Average Popularity</div>
        </div>
        <div class="stats-card">
            <div class="stats-value">{{ stats.movies_with_votes }}</div>
            <div style="color: var(--text-muted); margin-top: 1rem;">Movies with Votes</div>
        </div>
    </div>
    
    <div class="detail-container" style="max-width: 600px; margin: 0 auto;">
        <h2 style="text-align: center; margin-bottom: 2rem;">Taste Profile (Top Genres)</h2>
        <canvas id="genreChart"></canvas>
    </div>
    
    <div class="detail-container" style="margin-top: 3rem;">
        <h2 style="text-align: center; margin-bottom: 2rem;">📈 Trend Forecasting</h2>
        <p style="text-align: center; color: var(--text-muted); margin-bottom: 2rem;">Linear Regression projections for the next year based on historical releases.</p>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem;">
            {% for genre, change in stats.trends.items() %}
            <div style="background: var(--bg-color); padding: 1.5rem; border-radius: 12px; text-align: center; border: 1px solid rgba(255,255,255,0.05);">
                <div style="font-size: 1.2rem; font-weight: bold; margin-bottom: 0.5rem;">{{ genre }}</div>
                {% if change > 0 %}
                <div style="color: #10b981; font-size: 1.8rem; font-weight: 800;">▲ +{{ change|round(1) }}%</div>
                {% else %}
                <div style="color: #ef4444; font-size: 1.8rem; font-weight: 800;">▼ {{ change|round(1) }}%</div>
                {% endif %}
            </div>
            {% endfor %}
        </div>
    </div>
</div>
<script>
    const ctx = document.getElementById('genreChart').getContext('2d');
    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: {{ stats.chart_labels | tojson }},
            datasets: [{
                data: {{ stats.chart_values | tojson }},
                backgroundColor: [
                    'rgba(59, 130, 246, 0.8)',
                    'rgba(139, 92, 246, 0.8)',
                    'rgba(16, 185, 129, 0.8)',
                    'rgba(245, 158, 11, 0.8)',
                    'rgba(239, 68, 68, 0.8)',
                    'rgba(236, 72, 153, 0.8)'
                ],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { position: 'bottom', labels: { color: '#f8fafc' } }
            }
        }
    });
</script>
''' + BASE_JS + '''
</body></html>
'''

ERROR_TEMPLATE = BASE_CSS + '''
<!DOCTYPE html>
<html><head><title>Error</title></head><body>
<div class="container" style="text-align: center; padding-top: 10vh;">
    <h1 style="color: #ef4444; font-size: 4rem;">Oops!</h1>
    <p style="font-size: 1.5rem; margin-bottom: 2rem;">{{ message }}</p>
    <a href="/" class="btn" style="font-size: 1.2rem; padding: 1rem 2rem;">Return Home</a>
</div>
</body></html>
'''

# ========== MAIN ==========#
if __name__ == '__main__':
    app.run(debug=True, port=5000)
