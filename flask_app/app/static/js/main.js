// Main JavaScript for MovieFlix

document.addEventListener('DOMContentLoaded', function() {
    setupSearchFunctionality();
    setupNavigation();
});

/**
 * Setup search functionality
 */
function setupSearchFunctionality() {
    const searchInput = document.getElementById('searchInput');
    const searchBtn = document.querySelector('.search-btn');
    
    if (searchInput && searchBtn) {
        searchBtn.addEventListener('click', performSearch);
        searchInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                performSearch();
            }
        });
    }
}

/**
 * Perform search
 */
function performSearch() {
    const query = document.getElementById('searchInput').value;
    if (query.trim()) {
        window.location.href = `/movies?search=${encodeURIComponent(query)}`;
    }
}

/**
 * Setup navigation
 */
function setupNavigation() {
    // Active link highlighting
    const currentPath = window.location.pathname;
    const navLinks = document.querySelectorAll('.navbar-menu a');
    
    navLinks.forEach(link => {
        if (link.getAttribute('href') === currentPath) {
            link.style.opacity = '1';
            link.style.textDecoration = 'underline';
        }
    });
}

/**
 * Search movies via API
 * @param {string} query - Search query
 * @param {number} limit - Maximum results
 * @returns {Promise}
 */
async function searchMovies(query, limit = 10) {
    try {
        const response = await fetch(`/api/search?q=${encodeURIComponent(query)}&limit=${limit}`);
        if (!response.ok) throw new Error('Search failed');
        return await response.json();
    } catch (error) {
        console.error('Search error:', error);
        return [];
    }
}

/**
 * Get recommendations for a movie
 * @param {number} movieId - Movie ID
 * @param {number} n - Number of recommendations
 * @returns {Promise}
 */
async function getRecommendations(movieId, n = 5) {
    try {
        const response = await fetch(`/api/recommend?movie_id=${movieId}&n=${n}`);
        if (!response.ok) throw new Error('Failed to get recommendations');
        return await response.json();
    } catch (error) {
        console.error('Recommendation error:', error);
        return [];
    }
}

/**
 * Get movie details
 * @param {number} movieId - Movie ID
 * @returns {Promise}
 */
async function getMovieDetails(movieId) {
    try {
        const response = await fetch(`/api/movie/${movieId}`);
        if (!response.ok) throw new Error('Movie not found');
        return await response.json();
    } catch (error) {
        console.error('Movie details error:', error);
        return null;
    }
}

/**
 * Get popular movies
 * @param {number} limit - Maximum results
 * @returns {Promise}
 */
async function getPopularMovies(limit = 20) {
    try {
        const response = await fetch(`/api/popular?limit=${limit}`);
        if (!response.ok) throw new Error('Failed to fetch popular movies');
        return await response.json();
    } catch (error) {
        console.error('Popular movies error:', error);
        return [];
    }
}

/**
 * Get top-rated movies
 * @param {number} limit - Maximum results
 * @returns {Promise}
 */
async function getTopRatedMovies(limit = 20) {
    try {
        const response = await fetch(`/api/top-rated?limit=${limit}`);
        if (!response.ok) throw new Error('Failed to fetch top-rated movies');
        return await response.json();
    } catch (error) {
        console.error('Top-rated movies error:', error);
        return [];
    }
}

/**
 * Format number with commas
 * @param {number} num - Number to format
 * @returns {string}
 */
function formatNumber(num) {
    return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/**
 * Calculate match percentage color
 * @param {number} score - Similarity score (0-1)
 * @returns {string}
 */
function getMatchColor(score) {
    if (score >= 0.8) return '#27ae60'; // Green
    if (score >= 0.6) return '#f39c12'; // Orange
    if (score >= 0.4) return '#e74c3c'; // Red
    return '#95a5a6'; // Gray
}

/**
 * Create a movie card element
 * @param {object} movie - Movie data
 * @returns {HTMLElement}
 */
function createMovieCard(movie) {
    const card = document.createElement('div');
    card.className = 'movie-card';
    card.innerHTML = `
        <div class="movie-card-image">
            <div class="movie-placeholder">🎬</div>
        </div>
        <div class="movie-card-content">
            <h3 class="movie-title">${movie.title}</h3>
            <p class="movie-genres">${movie.genres.substring(0, 50)}</p>
            <div class="movie-stats">
                <span class="rating">⭐ ${movie.vote_average}/10</span>
                <span class="popularity">📊 ${movie.popularity.toFixed(1)}</span>
            </div>
            <button class="btn btn-primary btn-small" onclick="viewMovieDetails(${movie.id})">
                View Details
            </button>
        </div>
    `;
    return card;
}

/**
 * View movie details (placeholder)
 * @param {number} movieId - Movie ID
 */
function viewMovieDetails(movieId) {
    window.location.href = `/movie/${movieId}`;
}

/**
 * Toggle loading state
 * @param {boolean} isLoading - Loading state
 */
function setLoading(isLoading) {
    const body = document.body;
    if (isLoading) {
        body.classList.add('loading');
    } else {
        body.classList.remove('loading');
    }
}

/**
 * Show notification
 * @param {string} message - Notification message
 * @param {string} type - Notification type (success, error, info)
 */
function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 15px 20px;
        background: ${type === 'success' ? '#27ae60' : type === 'error' ? '#e74c3c' : '#3498db'};
        color: white;
        border-radius: 5px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        z-index: 1000;
        animation: slideIn 0.3s ease-out;
    `;
    
    document.body.appendChild(notification);
    
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease-out';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}

// Add animation keyframes
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(400px);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOut {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(400px);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);

// Export functions for use in HTML
window.movieFlix = {
    searchMovies,
    getRecommendations,
    getMovieDetails,
    getPopularMovies,
    getTopRatedMovies,
    formatNumber,
    getMatchColor,
    createMovieCard,
    viewMovieDetails,
    setLoading,
    showNotification
};
