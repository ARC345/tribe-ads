"""Tests on synthetic media (blank video, tone, silence) and one real public-domain film."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from tribe_ads import labels

FIXTURES = Path(__file__).parent / "fixtures"


def make_media(path, video, audio, seconds):
    """Write a synthetic mp4 with ffmpeg lavfi sources."""
    cmd = [labels.ffmpeg_exe(), "-y", "-loglevel", "error"]
    cmd += ["-f", "lavfi", "-i", video]
    if audio:
        cmd += ["-f", "lavfi", "-i", audio]
    subprocess.run([*cmd, "-t", str(seconds), "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    return labels.ensure_models(folder)


def test_blank_video_has_no_face_and_silence_has_no_speech(tmp_path, models):
    path = make_media(
        tmp_path / "blank.mp4", "color=black:s=320x240:r=24", "anullsrc=r=16000:cl=mono", 3
    )
    rows = labels.label_film(path, "blank", models)
    assert [r["second"] for r in rows] == [0, 1, 2]
    assert not any(r["face"] or r["speech"] for r in rows)


def test_tone_is_not_speech(tmp_path, models):
    path = make_media(tmp_path / "tone.mp4", "color=gray:s=320x240:r=24", "sine=f=440:r=16000", 3)
    assert not any(r["speech"] for r in labels.label_film(path, "tone", models))


def test_film_without_audio_track_has_no_speech(tmp_path, models):
    path = make_media(tmp_path / "mute.mp4", "color=gray:s=320x240:r=24", None, 2)
    rows = labels.label_film(path, "mute", models)
    assert len(rows) == 2
    assert not any(r["speech"] for r in rows)


def test_real_clip_has_face_and_speech(models):
    rows = labels.label_film(FIXTURES / "face_speech.mp4", "clip", models)
    assert len(rows) == 4
    assert all(r["face"] for r in rows)
    assert all(r["speech"] for r in rows)


def test_faces_per_second_takes_the_best_score_and_applies_the_height_floor():
    # Two frames for each second; each detection is (score, height as a share of the frame).
    frames = [[(0.7, 0.3)], [], [(0.95, 0.01)], [(0.4, 0.5)]]
    rows = labels.faces_per_second(frames, fps=2, n_seconds=2)
    assert rows[0] == {"face_score": 0.7, "face_height": 0.3}
    assert rows[1] == {"face_score": 0.4, "face_height": 0.5}  # the small face is ignored


def test_faces_per_second_with_no_frames_for_a_second():
    rows = labels.faces_per_second([[(0.9, 0.2)]], fps=2, n_seconds=2)
    assert rows[1] == {"face_score": 0.0, "face_height": 0.0}


def test_speech_per_second_is_the_share_of_speech_time():
    prob = np.zeros(2 * 16000 // 512 + 1)
    prob[:16] = 0.9  # 16 windows of 32 ms = 0.512 s
    share = labels.speech_per_second(prob, n_seconds=2)
    assert share[0] == pytest.approx(0.512, abs=1e-6)
    assert share[1] == 0


def test_bad_checksum_is_an_error(tmp_path):
    bad = tmp_path / "m.onnx"
    bad.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="sha256"):
        labels.check_sha256(bad, "0" * 64)


def test_transcript_words_skips_punctuation_tokens():
    words = [{"word": " .", "start": 0, "end": 1}, {"word": " Hi", "start": 1, "end": 2}]
    transcript = {"data": {"segments": [{"words": words}, {}]}}
    assert labels.transcript_words(transcript) == [(1, 2)]


def test_add_words_marks_the_seconds_where_the_two_speech_labels_agree():
    rows = labels.add_words([{"speech": True}, {"speech": True}, {"speech": False}], [(0.0, 1.0)])
    assert [r["speech_words"] for r in rows] == [True, False, False]
    assert [r["speech_sure"] for r in rows] == [True, False, True]
