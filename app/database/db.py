"""
SQLite Database Layer for the Smart Attendance System.

Tables:
1. Students
2. Face_Images
3. Face_Features
4. Attendance
5. Admin
6. System_Settings
"""

import os
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "attendance_system.db",
)


def get_db_path() -> str:
    return os.environ.get("LAE_DB_PATH", DEFAULT_DB_PATH)


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create all required tables and seed default admin & system settings."""
    conn = get_db_connection()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS Students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            year_of_study INTEGER NOT NULL CHECK (year_of_study BETWEEN 1 AND 6),
            email TEXT NOT NULL UNIQUE,
            consent_given INTEGER NOT NULL DEFAULT 1 CHECK (consent_given IN (0, 1)),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS Face_Images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            image_path TEXT NOT NULL,
            processed_path TEXT NOT NULL,
            is_test_sample INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES Students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS Face_Features (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            image_id INTEGER NOT NULL,
            feature_vector TEXT NOT NULL,
            reduced_vector TEXT NOT NULL,
            n_components INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES Students(student_id) ON DELETE CASCADE,
            FOREIGN KEY (image_id) REFERENCES Face_Images(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS Attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            student_name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('Present', 'Absent')),
            confidence_score REAL DEFAULT 0.0,
            method TEXT NOT NULL DEFAULT 'Face Recognition',
            modified_by TEXT DEFAULT 'System',
            created_at TEXT NOT NULL,
            UNIQUE (student_id, date),
            FOREIGN KEY (student_id) REFERENCES Students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS Admin (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'Administrator',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS System_Settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            description TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    now = datetime.now().isoformat(timespec="seconds")

    # Seed default administrator account if none exists
    existing_admin = cur.execute(
        "SELECT id FROM Admin WHERE username = ?", ("admin",)
    ).fetchone()
    if not existing_admin:
        cur.execute(
            """
            INSERT INTO Admin (username, password_hash, full_name, role, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "admin",
                generate_password_hash("admin123"),
                "System Administrator",
                "Administrator",
                now,
            ),
        )

    # Seed default system settings
    default_settings = [
        (
            "cosine_threshold",
            "0.72",
            "Minimum cosine similarity score required for positive recognition (0.0 - 1.0)",
        ),
        (
            "euclidean_threshold",
            "45.0",
            "Maximum Euclidean distance in Eigenface space allowed for positive recognition",
        ),
        (
            "n_components",
            "15",
            "Number of principal components (Eigenfaces) retained in PCA/SVD projection",
        ),
        (
            "image_size",
            "64",
            "Normalized square face image dimension (NxN pixels)",
        ),
        (
            "auto_mark_attendance",
            "true",
            "Automatically record attendance when a student face is recognized",
        ),
    ]
    for key, value, desc in default_settings:
        cur.execute(
            """
            INSERT OR IGNORE INTO System_Settings (key, value, description, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (key, value, desc, now),
        )

    conn.commit()
    conn.close()


def verify_admin(username: str, password: str):
    """Verify administrator credentials using secure password hash."""
    conn = get_db_connection()
    row = conn.execute(
        "SELECT id, username, password_hash, full_name, role FROM Admin WHERE username = ?",
        (username,),
    ).fetchone()
    conn.close()
    if row and check_password_hash(row["password_hash"], password):
        return {
            "id": row["id"],
            "username": row["username"],
            "full_name": row["full_name"],
            "role": row["role"],
        }
    return None


def get_setting(key: str, default: str = "") -> str:
    conn = get_db_connection()
    row = conn.execute(
        "SELECT value FROM System_Settings WHERE key = ?", (key,)
    ).fetchone()
    conn.close()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    conn = get_db_connection()
    now = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        """
        UPDATE System_Settings SET value = ?, updated_at = ? WHERE key = ?
        """,
        (str(value), now, key),
    )
    conn.commit()
    conn.close()


def get_all_settings() -> dict:
    conn = get_db_connection()
    rows = conn.execute(
        "SELECT key, value, description, updated_at FROM System_Settings"
    ).fetchall()
    conn.close()
    return {
        row["key"]: {
            "value": row["value"],
            "description": row["description"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    }
