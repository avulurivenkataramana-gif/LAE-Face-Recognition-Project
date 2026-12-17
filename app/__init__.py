"""Flask Application Factory for Smart Attendance System."""

import os
from flask import Flask
from app.database.db import init_db
from app.routes import api_bp, pages_bp


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.secret_key = os.environ.get("LAE_SECRET_KEY", "lae-eigenfaces-smart-attendance-2026")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

    init_db()
    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)

    return app
