"""
Flask Application Entry Point
Run this file to start the development server
"""

import os
import sys
from app import create_app

if __name__ == '__main__':
    # Create Flask app
    app = create_app(config_name='development')
    
    # Run the development server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        use_reloader=True
    )
