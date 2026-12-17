"""
Attendance Management, Analytics, and Reporting Service.
All statistics are computed directly from SQLite database records.
"""

from __future__ import annotations

import io
from datetime import datetime, date, timedelta
import pandas as pd

from app.database.db import get_db_connection


def mark_attendance(
    student_id: str,
    student_name: str,
    confidence_score: float = 0.0,
    method: str = "Face Recognition",
    target_date: str | None = None,
    status: str = "Present",
    modified_by: str = "System",
) -> dict:
    """
    Record attendance for a student on target_date (defaults to today).
    Prevents duplicate attendance on the same date.
    """
    now = datetime.now()
    rec_date = target_date or now.strftime("%Y-%m-%d")
    rec_time = now.strftime("%H:%M:%S")
    created_at = now.isoformat(timespec="seconds")

    conn = get_db_connection()
    existing = conn.execute(
        "SELECT id, status, time FROM Attendance WHERE student_id = ? AND date = ?",
        (student_id, rec_date),
    ).fetchone()

    if existing:
        conn.close()
        return {
            "recorded": False,
            "duplicate": True,
            "message": f"Attendance already recorded for {student_name} ({student_id}) on {rec_date} at {existing['time']} ({existing['status']}).",
            "date": rec_date,
            "time": existing["time"],
            "status": existing["status"],
        }

    conn.execute(
        """
        INSERT INTO Attendance
            (student_id, student_name, date, time, status, confidence_score, method, modified_by, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            student_id,
            student_name,
            rec_date,
            rec_time,
            status,
            float(confidence_score),
            method,
            modified_by,
            created_at,
        ),
    )
    conn.commit()
    conn.close()

    return {
        "recorded": True,
        "duplicate": False,
        "message": f"Attendance marked {status} for {student_name} ({student_id}) on {rec_date} at {rec_time}.",
        "date": rec_date,
        "time": rec_time,
        "status": status,
    }


def update_attendance_manual(
    student_id: str,
    target_date: str,
    status: str,
    admin_username: str,
) -> dict:
    """Allow authorized administrator to manually mark or correct attendance."""
    if status not in ("Present", "Absent"):
        raise ValueError("Status must be 'Present' or 'Absent'.")

    conn = get_db_connection()
    student = conn.execute(
        "SELECT student_id, name FROM Students WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    if not student:
        conn.close()
        raise ValueError(f"Student '{student_id}' not found.")

    now = datetime.now()
    rec_time = now.strftime("%H:%M:%S")
    created_at = now.isoformat(timespec="seconds")

    existing = conn.execute(
        "SELECT id FROM Attendance WHERE student_id = ? AND date = ?",
        (student_id, target_date),
    ).fetchone()

    if existing:
        conn.execute(
            """
            UPDATE Attendance
            SET status = ?, method = 'Manual', modified_by = ?, time = ?
            WHERE id = ?
            """,
            (status, admin_username, rec_time, existing["id"]),
        )
    else:
        conn.execute(
            """
            INSERT INTO Attendance
                (student_id, student_name, date, time, status, confidence_score, method, modified_by, created_at)
            VALUES (?, ?, ?, ?, ?, 0.0, 'Manual', ?, ?)
            """,
            (student_id, student["name"], target_date, rec_time, status, admin_username, created_at),
        )

    conn.commit()
    conn.close()
    return {
        "success": True,
        "student_id": student_id,
        "student_name": student["name"],
        "date": target_date,
        "status": status,
        "modified_by": admin_username,
    }


def get_attendance_records(
    date_filter: str = "",
    student_id: str = "",
    student_name: str = "",
    department: str = "",
    status: str = "",
) -> list[dict]:
    """Query attendance records joined with Students for filtering."""
    conn = get_db_connection()
    query = """
        SELECT a.id, a.student_id, a.student_name, s.department, s.year_of_study,
               a.date, a.time, a.status, a.confidence_score, a.method, a.modified_by
        FROM Attendance a
        JOIN Students s ON a.student_id = s.student_id
        WHERE 1=1
    """
    params: list = []
    if date_filter:
        query += " AND a.date = ?"
        params.append(date_filter)
    if student_id:
        query += " AND LOWER(a.student_id) LIKE ?"
        params.append(f"%{student_id.lower()}%")
    if student_name:
        query += " AND LOWER(a.student_name) LIKE ?"
        params.append(f"%{student_name.lower()}%")
    if department:
        query += " AND LOWER(s.department) = ?"
        params.append(department.lower())
    if status:
        query += " AND LOWER(a.status) = ?"
        params.append(status.lower())

    query += " ORDER BY a.date DESC, a.time DESC"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_dashboard_stats() -> dict:
    """Compute live dashboard KPIs and recent logs from SQLite."""
    today = date.today().strftime("%Y-%m-%d")
    conn = get_db_connection()

    total_students = conn.execute("SELECT COUNT(*) FROM Students").fetchone()[0]
    present_today = conn.execute(
        "SELECT COUNT(DISTINCT student_id) FROM Attendance WHERE date = ? AND status = 'Present'",
        (today,),
    ).fetchone()[0]
    explicit_absent_today = conn.execute(
        "SELECT COUNT(DISTINCT student_id) FROM Attendance WHERE date = ? AND status = 'Absent'",
        (today,),
    ).fetchone()[0]

    absent_today = max(total_students - present_today, explicit_absent_today)
    overall_pct = round((present_today / total_students) * 100.0, 1) if total_students > 0 else 0.0

    recent_logs = conn.execute(
        """
        SELECT a.student_id, a.student_name, s.department, a.date, a.time,
               a.status, a.confidence_score, a.method
        FROM Attendance a
        JOIN Students s ON a.student_id = s.student_id
        ORDER BY a.date DESC, a.time DESC
        LIMIT 8
        """
    ).fetchall()

    # 7-day trend for dashboard mini-chart
    trend = []
    for offset in range(6, -1, -1):
        d = (date.today() - timedelta(days=offset)).strftime("%Y-%m-%d")
        cnt = conn.execute(
            "SELECT COUNT(DISTINCT student_id) FROM Attendance WHERE date = ? AND status = 'Present'",
            (d,),
        ).fetchone()[0]
        trend.append({"date": d, "present": cnt, "absent": max(total_students - cnt, 0)})

    total_face_images = conn.execute(
        "SELECT COUNT(*) FROM Face_Images WHERE is_test_sample = 0"
    ).fetchone()[0]

    conn.close()
    return {
        "today": today,
        "total_students": total_students,
        "present_today": present_today,
        "absent_today": absent_today,
        "overall_percentage": overall_pct,
        "total_face_images": total_face_images,
        "recent_logs": [dict(r) for r in recent_logs],
        "weekly_trend": trend,
    }


def get_reports_data(period: str = "daily") -> dict:
    """
    Generate real database-backed analytics for Daily, Weekly, and Monthly reports.
    """
    conn = get_db_connection()
    today = date.today()
    if period == "weekly":
        start_date = (today - timedelta(days=6)).strftime("%Y-%m-%d")
    elif period == "monthly":
        start_date = (today - timedelta(days=29)).strftime("%Y-%m-%d")
    else:
        start_date = today.strftime("%Y-%m-%d")

    total_students = conn.execute("SELECT COUNT(*) FROM Students").fetchone()[0]

    working_days_rows = conn.execute(
        "SELECT DISTINCT date FROM Attendance WHERE date >= ? ORDER BY date ASC",
        (start_date,),
    ).fetchall()
    working_days = [r["date"] for r in working_days_rows]
    num_working_days = max(len(working_days), 1)

    total_present = conn.execute(
        "SELECT COUNT(*) FROM Attendance WHERE date >= ? AND status = 'Present'",
        (start_date,),
    ).fetchone()[0]
    total_absent_records = conn.execute(
        "SELECT COUNT(*) FROM Attendance WHERE date >= ? AND status = 'Absent'",
        (start_date,),
    ).fetchone()[0]

    expected_total = total_students * len(working_days)
    total_absent = max(expected_total - total_present, total_absent_records)

    # Department-wise breakdown
    dept_rows = conn.execute(
        """
        SELECT s.department,
               COUNT(DISTINCT s.student_id) AS student_count,
               SUM(CASE WHEN a.status = 'Present' AND a.date >= ? THEN 1 ELSE 0 END) AS present_count
        FROM Students s
        LEFT JOIN Attendance a ON s.student_id = a.student_id
        GROUP BY s.department
        ORDER BY s.department
        """,
        (start_date,),
    ).fetchall()

    department_stats = []
    for r in dept_rows:
        denom = max(r["student_count"] * len(working_days), 1)
        pct = round((r["present_count"] / denom) * 100.0, 1) if len(working_days) > 0 else 0.0
        department_stats.append(
            {
                "department": r["department"],
                "student_count": r["student_count"],
                "present_count": r["present_count"] or 0,
                "attendance_percentage": pct,
            }
        )

    # Individual student percentages
    student_rows = conn.execute(
        """
        SELECT s.student_id, s.name, s.department,
               SUM(CASE WHEN a.status = 'Present' AND a.date >= ? THEN 1 ELSE 0 END) AS days_present
        FROM Students s
        LEFT JOIN Attendance a ON s.student_id = a.student_id
        GROUP BY s.student_id
        ORDER BY s.student_id
        """,
        (start_date,),
    ).fetchall()

    individual_stats = []
    for r in student_rows:
        dp = r["days_present"] or 0
        wd = len(working_days)
        da = max(wd - dp, 0)
        pct = round((dp / wd) * 100.0, 2) if wd > 0 else 0.0
        individual_stats.append(
            {
                "student_id": r["student_id"],
                "name": r["name"],
                "department": r["department"],
                "days_present": dp,
                "days_absent": da,
                "working_days": wd,
                "attendance_percentage": pct,
            }
        )

    # Daily trend series within window
    trend_rows = conn.execute(
        """
        SELECT date,
               SUM(CASE WHEN status = 'Present' THEN 1 ELSE 0 END) AS present_count
        FROM Attendance
        WHERE date >= ?
        GROUP BY date
        ORDER BY date ASC
        """,
        (start_date,),
    ).fetchall()
    trend = [
        {
            "date": r["date"],
            "present": r["present_count"],
            "absent": max(total_students - r["present_count"], 0),
        }
        for r in trend_rows
    ]

    conn.close()
    return {
        "period": period,
        "start_date": start_date,
        "working_days": len(working_days),
        "total_students": total_students,
        "total_present": total_present,
        "total_absent": total_absent,
        "department_stats": department_stats,
        "individual_stats": individual_stats,
        "trend": trend,
    }


def get_student_analytics(student_id: str) -> dict | None:
    """Compute detailed student-wise attendance analytics from SQLite."""
    conn = get_db_connection()
    student = conn.execute(
        "SELECT * FROM Students WHERE student_id = ?", (student_id,)
    ).fetchone()
    if not student:
        conn.close()
        return None

    face_row = conn.execute(
        "SELECT image_path, processed_path FROM Face_Images WHERE student_id = ? AND is_test_sample = 0 ORDER BY id ASC LIMIT 1",
        (student_id,),
    ).fetchone()

    all_working_days = conn.execute(
        "SELECT DISTINCT date FROM Attendance ORDER BY date ASC"
    ).fetchall()
    total_working_days = len(all_working_days)

    days_present = conn.execute(
        "SELECT COUNT(DISTINCT date) FROM Attendance WHERE student_id = ? AND status = 'Present'",
        (student_id,),
    ).fetchone()[0]

    days_absent = max(total_working_days - days_present, 0)
    attendance_percentage = (
        round((days_present / total_working_days) * 100.0, 2)
        if total_working_days > 0
        else 0.0
    )

    history = conn.execute(
        """
        SELECT date, time, status, confidence_score, method, modified_by
        FROM Attendance
        WHERE student_id = ?
        ORDER BY date DESC, time DESC
        """,
        (student_id,),
    ).fetchall()

    # Monthly aggregation (YYYY-MM)
    monthly_rows = conn.execute(
        """
        SELECT SUBSTR(date, 1, 7) AS month,
               SUM(CASE WHEN status = 'Present' THEN 1 ELSE 0 END) AS present_days,
               COUNT(*) AS recorded_days
        FROM Attendance
        WHERE student_id = ?
        GROUP BY SUBSTR(date, 1, 7)
        ORDER BY month ASC
        """,
        (student_id,),
    ).fetchall()

    conn.close()

    return {
        "student": dict(student),
        "face_preview": face_row["image_path"] if face_row else None,
        "processed_preview": face_row["processed_path"] if face_row else None,
        "total_working_days": total_working_days,
        "days_present": days_present,
        "days_absent": days_absent,
        "attendance_percentage": attendance_percentage,
        "formula_used": f"({days_present} / {total_working_days}) * 100 = {attendance_percentage}%",
        "history": [dict(h) for h in history],
        "monthly_graph": [dict(m) for m in monthly_rows],
    }


def export_attendance_csv(
    date_filter: str = "",
    department: str = "",
    status: str = "",
) -> str:
    """Export filtered attendance records to CSV using Pandas."""
    records = get_attendance_records(
        date_filter=date_filter,
        department=department,
        status=status,
    )
    if not records:
        df = pd.DataFrame(
            columns=[
                "student_id",
                "student_name",
                "department",
                "year_of_study",
                "date",
                "time",
                "status",
                "confidence_score",
                "method",
                "modified_by",
            ]
        )
    else:
        df = pd.DataFrame(records)[
            [
                "student_id",
                "student_name",
                "department",
                "year_of_study",
                "date",
                "time",
                "status",
                "confidence_score",
                "method",
                "modified_by",
            ]
        ]

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()
