from collections import Counter
import os
import re
import emoji
import pandas as pd
from wordcloud import WordCloud

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
URL_PATTERN = re.compile(r'https?://[^\s<>"]+|www\.[^\s<>"]+', re.IGNORECASE)


def load_stop_words():
    path = os.path.join(BASE_DIR, 'stop_hinglish.txt')
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return set(f.read().split())
        except Exception:
            pass
    return {
        "hai", "ki", "ke", "ka", "ko", "se", "mein", "me", "par", "ye", "wo", "aur", "toh", "bhi",
        "kya", "kyu", "kyun", "kab", "kahan", "the", "to", "is", "in", "and", "a", "for", "of", "on",
        "you", "i", "it", "my", "me", "we", "they", "are", "was", "were", "this", "that", "media", "omitted"
    }


def fetch_stats(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    # 1. Total messages
    num_messages = df.shape[0]

    # 2. Total words
    words = []
    for message in df['message']:
        words.extend(message.split())

    # 3. Media shared (<image omitted>, <sticker omitted>, <video omitted>, etc.)
    num_media_messages = df[df['message'].str.contains('omitted>', na=False)].shape[0]

    # 4. Links shared
    links = []
    for message in df['message']:
        links.extend(URL_PATTERN.findall(message))

    return num_messages, len(words), num_media_messages, len(links)


def most_busy_users(df):
    temp = df[df['user'] != 'group_notification']
    x = temp['user'].value_counts().head()

    percent_df = round((temp['user'].value_counts() / temp.shape[0]) * 100, 2).reset_index()
    percent_df.columns = ['name', 'percent']

    return x, percent_df


def monthly_timeline(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    timeline = df.groupby(['year', 'month_num', 'month']).count()['message'].reset_index()

    time = []
    for i in range(timeline.shape[0]):
        time.append(timeline['month'][i] + "-" + str(timeline['year'][i]))

    timeline['time'] = time
    return timeline


def daily_timeline(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df.groupby('only_date').count()['message'].reset_index()


def week_activity_map(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['day_name'].value_counts()


def month_activity_map(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['month'].value_counts()


def activity_heatmap(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    user_heatmap = df.pivot_table(
        index='day_name',
        columns='period',
        values='message',
        aggfunc='count'
    ).fillna(0)

    return user_heatmap


def _filter_clean_messages(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[~temp['message'].str.contains('omitted>|This message was deleted', na=False)]
    return temp


def create_wordcloud(selected_user, df):
    stop_words = load_stop_words()

    temp = _filter_clean_messages(selected_user, df).copy()

    def remove_stop_words(message):
        y = []
        for word in message.lower().split():
            clean_word = word.strip('.,!?()[]{}"\'')
            if clean_word and clean_word not in stop_words:
                y.append(clean_word)
        return " ".join(y)

    temp['message'] = temp['message'].apply(remove_stop_words)
    text = temp['message'].str.cat(sep=" ").strip()

    if not text:
        return None

    def apple_color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        if font_size >= 50:
            return "#0071E3"
        elif font_size >= 30:
            return "#5856D6"
        return "#6E6E73"

    wc = WordCloud(
        width=960,
        height=440,
        min_font_size=12,
        background_color='#FFFFFF',
        color_func=apple_color_func,
        prefer_horizontal=0.92,
        max_words=100
    )
    return wc.generate(text)


def most_common_words(selected_user, df):
    stop_words = load_stop_words()

    temp = _filter_clean_messages(selected_user, df)

    words = []
    for message in temp['message']:
        for word in message.lower().split():
            clean_word = word.strip('.,!?()[]{}"\'')
            if clean_word and clean_word not in stop_words:
                words.append(clean_word)

    return pd.DataFrame(Counter(words).most_common(20))


def emoji_helper(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    emojis = []
    for message in df['message']:
        emojis.extend([c for c in message if emoji.is_emoji(c)])

    return pd.DataFrame(Counter(emojis).most_common(len(Counter(emojis))))
    # Add to helper.py
def behavioral_metrics(selected_user, df):
    clean = df[df['user'] != 'group_notification'].copy().sort_values('date')
    if clean.empty:
        return {}

    # Detect speaker turns
    clean['prev_user'] = clean['user'].shift(1)
    clean['prev_date'] = clean['date'].shift(1)
    clean['gap_mins'] = (clean['date'] - clean['prev_date']).dt.total_seconds() / 60.0

    # 1. Conversation Starters (messages sent after >= 6 hours of silence)
    starters = clean[(clean['gap_mins'] >= 360) | (clean['prev_user'].isna())]
    starter_counts = starters['user'].value_counts().to_dict()

    # 2. Reply Latency (median minutes taken to reply when speaker changes, capped at 12 hrs)
    turns = clean[(clean['user'] != clean['prev_user']) & (clean['gap_mins'] <= 720)]
    median_reply_mins = turns.groupby('user')['gap_mins'].median().round(1).to_dict()

    # 3. Double-texting count (consecutive messages by same user > 2 mins apart)
    double_texts = clean[(clean['user'] == clean['prev_user']) & (clean['gap_mins'] >= 2)]
    double_text_counts = double_texts['user'].value_counts().to_dict()

    # 4. Question ratio (engagement signal)
    clean['has_q'] = clean['message'].str.contains(r'\?', regex=True)
    question_pct = (clean.groupby('user')['has_q'].mean() * 100).round(1).to_dict()

    if selected_user != 'Overall':
        return {
            "user": selected_user,
            "initiations": int(starter_counts.get(selected_user, 0)),
            "median_reply_mins": float(median_reply_mins.get(selected_user, 0)),
            "double_texts": int(double_text_counts.get(selected_user, 0)),
            "question_pct": float(question_pct.get(selected_user, 0)),
        }

    return {
        "initiations": starter_counts,
        "median_reply_mins": median_reply_mins,
        "double_texts": double_text_counts,
        "question_pct": question_pct,
    }