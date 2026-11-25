import preprocessor
import helper
import ai_engine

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

    print("3. Testing AI Engine (Qwen3 JSON & No-Think)...")
    res = ai_engine.generate_next_replies(
        "Prince", "Rahul", "Close Friend",
        ["Rahul: Oi bro kal class ase nki?", "Prince: Haan ase sage"],
        "Confirm going together"
    )
    assert "replies" in res and len(res["replies"]) >= 1, f"Bad AI output: {res}"
    print("   -> PASSED:", res["detected_language_style"])

if __name__ == "__main__":
    run_tests()
    print("\nALL BACKEND TESTS PASSED!")