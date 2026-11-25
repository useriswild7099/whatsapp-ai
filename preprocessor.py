import re
import pandas as pd


def preprocess(data):
    # Normalize hidden Unicode spaces exported by iOS/Android WhatsApp
    data = data.replace('\u202f', ' ').replace('\xa0', ' ').replace('\u200e', '')

    # Unified regex matching both:
    # 1) iOS:     [16/11/26, 11:28:05 PM] or [11/16/2026, 23:28]
    # 2) Android: 16/11/2026, 11:28 pm - or 16/11/26, 23:28 -
    pattern = (
        r'(?:\[\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?\]\s'
        r'|\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?\s-\s)'
    )

    raw_messages = re.split(pattern, data)[1:]
    dates = re.findall(pattern, data)

    if not raw_messages or not dates:
        raise ValueError("Could not detect valid WhatsApp timestamps in the uploaded file.")

    # Clean brackets and trailing ' - ' from extracted timestamp strings
    clean_dates = [
        d.strip().lstrip('[').rstrip(']').removesuffix(' -').strip()
        for d in dates
    ]

    df = pd.DataFrame({'user_message': raw_messages, 'message_date': clean_dates})

    # Parse dates flexibly (dayfirst=True handles Indian DD/MM/YYYY exports first, falling back cleanly)
    parsed_dates = pd.to_datetime(df['message_date'], dayfirst=True, format='mixed', errors='coerce')
    if parsed_dates.isna().all():
        parsed_dates = pd.to_datetime(df['message_date'], dayfirst=False, format='mixed', errors='coerce')

    df['date'] = parsed_dates
    df.dropna(subset=['date'], inplace=True)
    df.drop(columns=['message_date'], inplace=True)

    users = []
    clean_messages = []

    for msg in df['user_message']:
        entry = re.split(r'([\w\W]+?):\s', msg, maxsplit=1)
        if entry[1:]:
            users.append(entry[1].strip())
            clean_messages.append(entry[2].strip())
        else:
            users.append('group_notification')
            clean_messages.append(entry[0].strip())

    df['user'] = users
    df['message'] = clean_messages
    df.drop(columns=['user_message'], inplace=True)

    df['only_date'] = df['date'].dt.date
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month_name()
    df['month_num'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute

    period = []
    for hour in df['hour']:
        if hour == 23:
            period.append("23-00")
        elif hour == 0:
            period.append("00-1")
        else:
            period.append(f"{hour}-{hour + 1}")

    df['period'] = period
    df.reset_index(drop=True, inplace=True)

    return df