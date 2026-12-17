"""Page routes for the 9 navigation views."""

from flask import Blueprint, render_template

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/")
def dashboard():
    return render_template("dashboard.html", active_page="dashboard")


@pages_bp.route("/registration")
def registration():
    return render_template("registration.html", active_page="registration")


@pages_bp.route("/recognition")
def recognition():
    return render_template("recognition.html", active_page="recognition")


@pages_bp.route("/attendance")
def attendance():
    return render_template("attendance.html", active_page="attendance")


@pages_bp.route("/reports")
def reports():
    return render_template("reports.html", active_page="reports")


@pages_bp.route("/analytics")
def analytics():
    return render_template("analytics.html", active_page="analytics")


@pages_bp.route("/lab")
def lab():
    return render_template("lab.html", active_page="lab")


@pages_bp.route("/explanation")
def explanation():
    return render_template("explanation.html", active_page="explanation")


@pages_bp.route("/settings")
def settings():
    return render_template("settings.html", active_page="settings")
