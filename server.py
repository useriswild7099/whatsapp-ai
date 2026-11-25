import base64
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from wordcloud import WordCloud
import preprocessor
import helper
import ai_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _asset_path(filename):
    return os.path.join(BASE_DIR, filename)


def build_transparent_wordcloud(selected_user, df):
    with open(_asset_path("stop_hinglish.txt"), "r", encoding="utf-8") as f:
        stop_words = set(f.read().split())

    temp = helper._filter_clean_messages(selected_user, df).copy()

    def remove_stop_words(message):
        cleaned = []
        for word in message.lower().split():
            w = word.strip('.,!?()[]{}"\'')
            if w and w not in stop_words:
                cleaned.append(w)
        return " ".join(cleaned)

    temp["message"] = temp["message"].apply(remove_stop_words)
    text = temp["message"].str.cat(sep=" ").strip()
    if not text:
        return None

    def apple_palette(word, font_size, position, orientation, random_state=None, **kwargs):
        if font_size >= 50:
            return "#0071E3"
        elif font_size >= 30:
            return "#5856D6"
        return "#6E6E73"

    wc = WordCloud(
        width=960,
        height=440,
        min_font_size=12,
        background_color=None,
        mode="RGBA",
        color_func=apple_palette,
        prefer_horizontal=0.92,
        max_words=100,
    ).generate(text)

    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class ChatInsightsHandler(BaseHTTPRequestHandler):
    def _send_json(self, data, status=200):
        out = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        path = self.path.split("?")[0]
        has_landing = os.path.exists(_asset_path("landing.html"))
        route_map = {
            "/": "landing.html" if has_landing else "index.html",
            "/landing.html": "landing.html" if has_landing else "index.html",
            "/app": "index.html",
            "/index.html": "index.html",
        }
        target = route_map.get(path)
        target_path = _asset_path(target) if target else None
        if target_path and os.path.exists(target_path):
            with open(target_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))

        try:
            if self.path == "/api/analyze":
                self._handle_analyze(payload)
            elif self.path == "/api/profile":
                self._handle_profile(payload)
            elif self.path == "/api/reply":
                self._handle_reply(payload)
            elif self.path == "/api/summarize":
                self._handle_summarize(payload)
            else:
                self.send_error(404)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def _handle_analyze(self, payload):
        raw_text = payload.get("text", "")
        selected_user = payload.get("user", "Overall")
        df = preprocessor.preprocess(raw_text)

        users = df["user"].unique().tolist()
        if "group_notification" in users:
            users.remove("group_notification")
        users.sort()
        users.insert(0, "Overall")

        active_df = df if selected_user == "Overall" else df[df["user"] == selected_user]
        date_min = active_df["only_date"].min()
        date_max = active_df["only_date"].max()
        total_days = max((date_max - date_min).days + 1, 1)

        num_messages, words, num_media, num_links = helper.fetch_stats(selected_user, df)

        daily_df = helper.daily_timeline(selected_user, df)
        daily = [{"date": str(r["only_date"]), "count": int(r["message"])} for _, r in daily_df.iterrows()]

        monthly_df = helper.monthly_timeline(selected_user, df)
        monthly = [{"label": r["time"], "value": int(r["message"])} for _, r in monthly_df.iterrows()]

        busy_x, share_df = helper.most_busy_users(df)
        busy_users = [{"name": str(idx), "count": int(val)} for idx, val in busy_x.items()]
        share_users = [{"name": str(r["name"]), "percent": float(r["percent"])} for _, r in share_df.head(6).iterrows()]

        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        period_order = ["00-1"] + [f"{h}-{h+1}" for h in range(1, 23)] + ["23-00"]
        raw_hm = helper.activity_heatmap(selected_user, df).reindex(index=day_order, columns=period_order).fillna(0)
        heatmap = [{"day": day, "values": [int(v) for v in raw_hm.loc[day].tolist()]} for day in day_order]

        day_series = helper.week_activity_map(selected_user, df).reindex(day_order).fillna(0)
        busy_days = [{"label": d[:3], "value": int(v)} for d, v in day_series.items()]

        month_series = helper.month_activity_map(selected_user, df)
        busy_months = [{"label": str(m)[:3], "value": int(v)} for m, v in month_series.items()]

        common_df = helper.most_common_words(selected_user, df).head(12)
        common_words = [{"word": str(r[0]), "count": int(r[1])} for _, r in common_df.iterrows()] if not common_df.empty else []

        emoji_df = helper.emoji_helper(selected_user, df).head(16)
        emojis = [{"emoji": str(r[0]), "count": int(r[1])} for _, r in emoji_df.iterrows()] if not emoji_df.empty else []

        messages = [
            {
                "date": r["date"].strftime("%b %d, %Y · %I:%M %p"),
                "user": str(r["user"]),
                "message": str(r["message"]),
            }
            for _, r in active_df.iterrows()
        ]

        behavior = helper.behavioral_metrics(selected_user, df) if hasattr(helper, "behavioral_metrics") else {}

        self._send_json({
            "users": users,
            "meta": {
                "start_date": date_min.strftime("%b %d, %Y"),
                "end_date": date_max.strftime("%b %d, %Y"),
                "days": total_days,
                "participants": len(users) - 1,
            },
            "stats": {
                "messages": int(num_messages),
                "msg_per_day": round(num_messages / total_days, 1),
                "words": int(words),
                "avg_words": round(words / num_messages, 1) if num_messages else 0,
                "media": int(num_media),
                "media_pct": round((num_media / num_messages) * 100, 1) if num_messages else 0,
                "links": int(num_links),
            },
            "behavior": behavior,
            "daily": daily,
            "monthly": monthly,
            "busy_users": busy_users,
            "share_users": share_users,
            "heatmap": heatmap,
            "busy_days": busy_days,
            "busy_months": busy_months,
            "wordcloud_b64": build_transparent_wordcloud(selected_user, df),
            "common_words": common_words,
            "emojis": emojis,
            "messages": messages,
        })

    def _handle_profile(self, payload):
        df = preprocessor.preprocess(payload.get("text", ""))
        target_user = payload.get("target_user", "")
        relationship = payload.get("relationship", "Friend")
        ai_config = payload.get("ai_config") or {}

        clean = helper._filter_clean_messages(target_user, df)
        samples = [f"{r['user']}: {r['message']}" for _, r in clean.tail(50).iterrows()]
        stats = helper.behavioral_metrics(target_user, df) if hasattr(helper, "behavioral_metrics") else {}

        result = ai_engine.generate_deep_profile(target_user, relationship, stats, samples, ai_config=ai_config)
        self._send_json(result)

    def _handle_reply(self, payload):
        df = preprocessor.preprocess(payload.get("text", ""))
        my_name = payload.get("my_name", "Me")
        target_user = payload.get("target_user", "")
        relationship = payload.get("relationship", "Friend")
        goal = payload.get("goal", "")
        ai_config = payload.get("ai_config") or {}

        clean = df[df["user"] != "group_notification"].tail(20)
        recent = [f"{r['user']}: {r['message']}" for _, r in clean.iterrows()]

        result = ai_engine.generate_next_replies(my_name, target_user, relationship, recent, goal, ai_config=ai_config)
        self._send_json(result)

    def _handle_summarize(self, payload):
        df = preprocessor.preprocess(payload.get("text", ""))
        selected_user = payload.get("user", "Overall")
        focus = payload.get("focus", "").strip()
        ai_config = payload.get("ai_config") or {}

        clean = helper._filter_clean_messages(selected_user, df)
        formatted = [
            f"[{r['date'].strftime('%d %b')}] {r['user']}: {r['message']}"
            for _, r in clean.iterrows()
        ]

        result = ai_engine.summarize_full_chat(formatted, focus_topic=focus, ai_config=ai_config)
        self._send_json(result)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    server = ThreadingHTTPServer((host, port), ChatInsightsHandler)
    print(f"Chat Insights running at http://{host}:{port}")
    server.serve_forever()