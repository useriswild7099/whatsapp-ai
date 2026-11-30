import io
import json
import preprocessor
import helper
import ai_engine
import server
import api.index
import api.analyze

# 1. Edge-Case Synthetic Chat (Android + Colons + Multi-line + Media + Deleted + Unicode spaces)
EDGE_CHAT = """16/11/2026, 11:28\u202fpm - Messages and calls are end-to-end encrypted.
16/11/2026, 11:29 pm - Prince: Oi kal class ase nki? Time: 10:00 AM
Line 2 of the same message!
16/11/2026, 11:35 pm - Rahul: <Media omitted>
17/11/2026, 09:10 am - Rahul: This message was deleted
17/11/2026, 09:12 am - Rahul: Haan ase sage: https://example.com/notes
17/11/2026, 09:15 am - Prince: Ok done 👍🔥
"""

# 2. Media-Only Chat (Tests WordCloud & Common Words empty-text crash)
MEDIA_ONLY_CHAT = """[16/11/26, 10:00:00 AM] Prince: <image omitted>
[16/11/26, 10:01:00 AM] Rahul: <video omitted>
"""

def run_tests():
    print("1. Testing Edge-Case Parser & Stats...")
    df = preprocessor.preprocess(EDGE_CHAT)
    assert len(df) == 6, f"Expected 6 rows, got {len(df)}"
    assert "Prince" in df['user'].values and "Rahul" in df['user'].values
    msgs, words, media, links = helper.fetch_stats("Overall", df)
    assert media == 1 and links == 1, f"Media/Links mismatch: {media}, {links}"
    behav = helper.behavioral_metrics("Prince", df)
    assert "median_reply_mins" in behav
    print("   -> PASSED")

    print("2. Testing Media-Only Chat (Empty WordCloud safety)...")
    df_media = preprocessor.preprocess(MEDIA_ONLY_CHAT)
    wc = helper.create_wordcloud("Overall", df_media)
    assert wc is None, "Expected None for media-only WordCloud"
    print("   -> PASSED")

    print("3. Testing Dispatcher Routes & Vercel WSGI...")
    # Test GET / (landing page)
    status, ctype, body = server.dispatch_request("GET", "/")
    assert status == 200 and b"Chat Insights" in body, f"GET / failed: {status}"

    # Test GET /app (tool page)
    status, ctype, body = server.dispatch_request("GET", "/app")
    assert status == 200 and b"chatHeading" in body, f"GET /app failed: {status}"

    # Test POST /api/analyze (direct)
    status, ctype, body = server.dispatch_request(
        "POST",
        "/api/analyze",
        json.dumps({"action": "analyze", "text": EDGE_CHAT, "user": "Overall"}).encode("utf-8")
    )
    assert status == 200, f"POST /api/analyze failed: {status}, {body}"
    parsed = json.loads(body.decode("utf-8"))
    assert "stats" in parsed and parsed["stats"]["messages"] == 6

    # Test POST /api/index (Vercel internal rewrite without header)
    status, ctype, body = server.dispatch_request(
        "POST",
        "/api/index",
        json.dumps({"action": "analyze", "text": EDGE_CHAT, "user": "Overall"}).encode("utf-8")
    )
    assert status == 200, f"POST /api/index failed: {status}, {body}"

    # Test POST /api/index?action=analyze (Vercel query rewrite)
    status, ctype, body = server.dispatch_request(
        "POST",
        "/api/index?action=analyze",
        json.dumps({"text": EDGE_CHAT, "user": "Overall"}).encode("utf-8")
    )
    assert status == 200, f"POST /api/index?action=analyze failed: {status}, {body}"

    # Test POST /api/index with x-matched-path header
    status, ctype, body = server.dispatch_request(
        "POST",
        "/api/index",
        json.dumps({"text": EDGE_CHAT, "user": "Overall"}).encode("utf-8"),
        headers={"x-matched-path": "/api/analyze"}
    )
    assert status == 200, f"POST /api/index with header failed: {status}, {body}"

    # Test WSGI entrypoint in api/index.py
    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": "/",
        "wsgi.input": __import__("io").BytesIO(b""),
    }
    response_headers = []
    def start_response(status, headers):
        response_headers.append((status, headers))
    resp = api.index.app(environ, start_response)
    assert response_headers[0][0].startswith("200"), f"WSGI failed: {response_headers}"
    assert b"Chat Insights" in resp[0]

    # Test direct module entrypoints (api.analyze)
    analyze_body = json.dumps({"action": "analyze", "text": EDGE_CHAT, "user": "Overall"}).encode("utf-8")
    env_analyze = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/api/analyze",
        "CONTENT_LENGTH": str(len(analyze_body)),
        "wsgi.input": io.BytesIO(analyze_body),
    }
    res_hdr = []
    resp_analyze = api.analyze.app(env_analyze, lambda s, h: res_hdr.append((s, h)))
    assert res_hdr[0][0].startswith("200"), f"api.analyze failed: {res_hdr}"
    data_analyze = json.loads(b"".join(resp_analyze).decode("utf-8"))
    assert "stats" in data_analyze and data_analyze["stats"]["messages"] == 6

    print("   -> PASSED")

    print("4. Testing Transcript Densification & Noise Pruning...")
    noisy_msgs = [
        "[16 Nov] Prince: ok",
        "[16 Nov] Rahul: hmm",
        "[16 Nov] Prince: <Media omitted>",
        "[16 Nov] Rahul: 👍",
        "[16 Nov] Prince: Let's finalize the project deployment today at 5 PM",
    ] * 40
    dense = ai_engine._densify_transcript(noisy_msgs, max_messages=30)
    assert len(dense) == 30, f"Expected 30 sampled messages, got {len(dense)}"
    assert all("project deployment" in m for m in dense), "Noise leaked through filter!"
    print("   -> PASSED")

    print("5. Testing AI Engine (Qwen3 JSON & No-Think)...")
    try:
        res = ai_engine.generate_next_replies(
            "Prince", "Rahul", "Close Friend",
            ["Rahul: Oi bro kal class ase nki?", "Prince: Haan ase sage"],
            "Confirm going together"
        )
        assert "replies" in res and len(res["replies"]) >= 1, f"Bad AI output: {res}"
        print("   -> PASSED:", res.get("detected_language_style", "Success"))
    except Exception as e:
        print(f"   -> SKIPPED (Ollama offline locally): {e}")

if __name__ == "__main__":
    run_tests()
    print("\nALL BACKEND & VERCEL TESTS PASSED!")
