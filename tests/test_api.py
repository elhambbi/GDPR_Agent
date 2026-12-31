from fastapi.testclient import TestClient

from app.api import app


def test_get_chat_redirects_to_ui():
    response = TestClient(app).get("/chat", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/"
