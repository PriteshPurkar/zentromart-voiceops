import pandas as pd
from datetime import datetime, timedelta
from src.config import PATHS

def calculate_business_deadline(start_date: str, business_days: int) -> str:
    """
    Calculates a future date by adding a specific number of business days.
    Business days are Monday to Saturday.
    Skips Sundays and the specific holidays listed in data/holidays.csv.
    
    Args:
        start_date: The starting date in YYYY-MM-DD format. 
                    If empty or invalid, defaults to '2026-10-20'.
        business_days: The number of business days to add.
    """
    # 1. Enforce the capstone's fixed reference date
    REFERENCE_DATE = "2026-10-20"
    
    if not start_date or not isinstance(start_date, str) or start_date.lower() in ["today", "now"]:
        start_date = REFERENCE_DATE
        
    try:
        # Parse the input date
        current_date = datetime.strptime(start_date, "%Y-%m-%d")
    except ValueError:
        # If the LLM passes a bad format, fallback to the reference date
        current_date = datetime.strptime(REFERENCE_DATE, "%Y-%m-%d")

    # 2. Load holidays from CSV
    holiday_dates = set()
    try:
        holidays_df = pd.read_csv(PATHS.data / "holidays.csv", dtype=str)
        holiday_dates = set(holidays_df['date'].tolist())
    except Exception as e:
        print(f"Warning: Could not load holidays.csv: {e}")

    # 3. Calculate the deadline
    added_days = 0
    while added_days < int(business_days):
        current_date += timedelta(days=1)
        
        # weekday() returns 0 for Monday, 6 for Sunday.
        # We skip Sunday (6) and any date in the holiday_dates set.
        date_str = current_date.strftime("%Y-%m-%d")
        if current_date.weekday() != 6 and date_str not in holiday_dates:
            added_days += 1

    return current_date.strftime("%Y-%m-%d")