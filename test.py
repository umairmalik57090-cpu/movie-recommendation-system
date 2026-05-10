import app
with app.app.test_request_context('/'):
    print(app.home())
