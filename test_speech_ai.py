"""
Unit & Integration Tests for CatSpeechAI:
1. Context slots (emotion, action, reward)
2. Triggers on bandit decision, reward received, emotion changed
3. Max 10 words per response constraint
4. Background thread generation & non-blocking polling
5. Idle response caching
6. ChatBox attachment & live sidebar display
"""
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pygame
from cat_speech_ai import CatSpeechAI
from chat_box import ChatBox


def test_cat_speech_ai():
    print("=" * 60)
    print("TEST: CatSpeechAI Unit & Integration Suite")
    print("=" * 60)

    # 1. Initialization and Background Thread check
    speech_ai = CatSpeechAI(use_llm_if_available=False, max_words=10)
    assert speech_ai._worker_thread is not None
    assert speech_ai._worker_thread.is_alive()
    print("[PASS] Speech AI initializes background worker thread")

    # 2. Strict Max 10 Words constraint check
    long_sentence = "This is a very long sentence designed to test if the speech AI strictly limits words to ten or fewer words"
    clamped = CatSpeechAI.clamp_words(long_sentence, max_words=10)
    words = clamped.split()
    assert len(words) <= 10, f"Expected <= 10 words, got {len(words)}: '{clamped}'"
    print(f"[PASS] Max 10-word limiter: '{clamped}' ({len(words)} words)")

    # 3. Test Trigger 1: Bandit Decision
    speech_ai.on_bandit_decision(emotion="happy", action="jump_fall", is_exploring=False)
    time.sleep(0.35)  # Wait for worker thread to process
    res = speech_ai.poll_speech()
    assert res is not None, "Expected speech from bandit decision"
    text, emo = res
    words = text.split()
    assert len(words) <= 10, f"Speech exceeded 10 words: '{text}'"
    print(f"[PASS] Bandit decision speech: '{text}' (emotion={emo}, words={len(words)})")

    # 4. Test Trigger 2: Reward Received (+1 and -1)
    # Positive reward
    speech_ai.on_reward_received(reward=1.0, emotion="happy", action="jump_fall")
    time.sleep(0.35)
    res_pos = speech_ai.poll_speech()
    assert res_pos is not None
    text_pos, emo_pos = res_pos
    assert len(text_pos.split()) <= 10
    print(f"[PASS] Reward +1 speech: '{text_pos}' (emotion={emo_pos})")

    # Negative reward / punish
    speech_ai.on_reward_received(reward=-1.0, emotion="fearful", action="slide")
    time.sleep(0.35)
    res_neg = speech_ai.poll_speech()
    assert res_neg is not None
    text_neg, emo_neg = res_neg
    assert len(text_neg.split()) <= 10
    print(f"[PASS] Punish -1 speech: '{text_neg}' (emotion={emo_neg})")

    # 5. Test Trigger 3: Emotion Changed
    # Reset last announced emotion
    speech_ai.last_speech_time = 0.0
    speech_ai.on_emotion_changed(new_emotion="sad", old_emotion="neutral")
    time.sleep(0.35)
    res_emo = speech_ai.poll_speech()
    assert res_emo is not None
    text_emo, emo_val = res_emo
    assert len(text_emo.split()) <= 10
    print(f"[PASS] Emotion change speech: '{text_emo}' (emotion={emo_val})")

    # 6. Test Idle Caching
    time.sleep(0.6)  # Let worker run during idle
    with speech_ai._cache_lock:
        bandit_cache_size = len(speech_ai._speech_cache["bandit"])
        reward_cache_size = len(speech_ai._speech_cache["reward"])
        emotion_cache_size = len(speech_ai._speech_cache["emotion"])
    assert bandit_cache_size > 0, "Idle cache should have populated bandit samples"
    assert reward_cache_size > 0, "Idle cache should have populated reward samples"
    assert emotion_cache_size > 0, "Idle cache should have populated emotion samples"
    print(f"[PASS] Idle caching populated: bandit={bandit_cache_size}, reward={reward_cache_size}, emotion={emotion_cache_size}")

    # 7. Test Integration with ChatBox
    pygame.init()
    chat = ChatBox(screen_height=720, screen_width=1280)
    chat.attach_speech_ai(speech_ai)

    # Queue a speech event
    speech_ai.on_reward_received(reward=1.0, emotion="happy", action="run")
    time.sleep(0.35)

    initial_history_len = len(chat.history)
    screen_surf = pygame.Surface((1280, 720))
    # update_and_draw triggers poll_speech_ai
    chat.update_and_draw(surface=screen_surf, force_draw=True)
    assert len(chat.history) == initial_history_len + 1, "ChatBox should receive pet speech"
    last_msg = chat.history[-1]
    assert last_msg["role"] == "Pet"
    assert len(last_msg["text"].split()) <= 10
    print(f"[PASS] ChatBox successfully received and rendered pet speech: '{last_msg['text']}'")

    # Clean shutdown
    speech_ai.stop()
    assert not speech_ai._worker_thread.is_alive()
    print("[PASS] Worker thread stopped cleanly")

    print("\nALL CAT SPEECH AI TESTS PASSED!")


if __name__ == "__main__":
    test_cat_speech_ai()
