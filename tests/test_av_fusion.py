import numpy as np

from lipreader.av_fusion import (
    AVFusionSession,
    build_audio_valid_mask,
    slice_whisper_encoder_for_video,
)


def test_slice_whisper_encoder_matches_exact_2x_visual_frames():
    enc_full = np.arange(1500 * 512, dtype=np.float32).reshape(1, 1500, 512)
    sliced = slice_whisper_encoder_for_video(enc_full, n_vis_frames=40)
    assert sliced.shape == (1, 80, 512)
    np.testing.assert_array_equal(sliced, enc_full[:, :80, :])

    # Short encoder output gets cleanly zero-padded to 2*T_v
    enc_short = np.ones((1, 20, 384), dtype=np.float32)
    padded = slice_whisper_encoder_for_video(enc_short, n_vis_frames=25)
    assert padded.shape == (1, 50, 384)
    assert np.all(padded[:, :20, :] == 1.0)
    assert np.all(padded[:, 20:, :] == 0.0)


def test_build_audio_valid_mask_maps_gaps_and_silence_to_25hz():
    # 10 visual frames @ 25 fps = 0.4s = 6400 samples @ 16 kHz (640 samples/frame)
    valid_16k = np.zeros(6400, dtype=bool)
    valid_16k[:1920] = True  # first 3 frames valid
    valid_16k[4480:] = True  # last 3 frames valid (middle 4 frames dropped gap)
    m = build_audio_valid_mask(10, audio_valid_16k=valid_16k, acoustics_active=True)
    assert m.shape == (1, 10, 1)
    assert m[0, :3, 0].tolist() == [1.0, 1.0, 1.0]
    assert m[0, 3:7, 0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert m[0, 7:, 0].tolist() == [1.0, 1.0, 1.0]

    # Inactive acoustics always zeroes mask regardless of buffer validity
    m_off = build_audio_valid_mask(10, audio_valid_16k=valid_16k, acoustics_active=False)
    assert float(m_off.sum()) == 0.0


def test_av_fusion_camera_only_identity_and_mock_session():
    fusion = object.__new__(AVFusionSession)
    fusion.available = True
    fusion.expected_aud_dim = 512
    calls = 0

    class FakeSession:
        def run(self, outputs, inputs):
            nonlocal calls
            calls += 1
            assert outputs == ["fused_feat", "fused_ctc_log_probs", "gate"]
            t_v = inputs["vis_feat"].shape[1]
            assert inputs["aud_feat"].shape == (1, 2 * t_v, 512)
            assert inputs["aud_valid"].shape == (1, t_v, 1)
            return [
                inputs["vis_feat"] + 0.5,
                np.zeros((t_v, 5049), dtype=np.float32),
                np.full((1, t_v, 1), 0.85, dtype=np.float32),
            ]

    fusion.session = FakeSession()
    vis = np.ones((1, 20, 768), dtype=np.float32)

    # 1. Camera-only (aud_enc is None) bypasses ONNX completely and preserves vis bit-for-bit
    out_none = fusion.fuse(vis, None)
    assert not out_none.used_fusion
    assert calls == 0
    np.testing.assert_array_equal(out_none.fused_feat, vis)

    # 2. All-zero audio validity mask also bypasses ONNX completely
    aud = np.ones((1, 1500, 512), dtype=np.float32)
    out_zero = fusion.fuse(vis, aud, np.zeros((1, 20, 1), dtype=np.float32))
    assert not out_zero.used_fusion
    assert calls == 0
    np.testing.assert_array_equal(out_zero.fused_feat, vis)

    # 3. Mismatched audio encoder dim safely falls back to visual without crashing
    out_bad_dim = fusion.fuse(vis, np.ones((1, 1500, 384), dtype=np.float32))
    assert not out_bad_dim.used_fusion
    assert calls == 0

    # 4. Valid paired audio runs fusion cleanly
    out_ok = fusion.fuse(vis, aud, np.ones((1, 20, 1), dtype=np.float32))
    assert out_ok.used_fusion
    assert calls == 1
    assert out_ok.fused_log_probs is not None and out_ok.fused_log_probs.shape == (20, 5049)
    assert float(out_ok.gate.mean()) > 0.8
