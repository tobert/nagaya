//! Host unit tests for deterministic media windowing (`spec 11.20`).

use std::sync::Arc;

use nagaya_family_lfm3::media::audio;
use nagaya_family_lfm3::media::image::Rgb;
use nagaya_family_lfm3::media::video;
use nagaya_family_lfm3::media::window::{
    MAX_AUDIO_SAMPLES, MAX_AUDIO_SECONDS, MAX_ENCODER_SAMPLES, SILENCE_SEARCH_S, WindowError, cut_audio_samples,
    format_span_prefix, format_timestamp, window_video_decoded, window_wav,
};

fn make_wav_16k_mono_i16(samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&audio::RATE.to_le_bytes());
    out.extend_from_slice(&(audio::RATE * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn solid_frame(height: usize, width: usize, value: u8) -> Rgb {
    Rgb {
        height,
        width,
        bytes: vec![value; height * width * 3],
    }
}

#[test]
fn max_encoder_samples_is_exact_ceiling() {
    assert_eq!(MAX_ENCODER_SAMPLES, 2_621_680);
    assert_eq!(audio::frames(MAX_ENCODER_SAMPLES), audio::MAX_FRAMES);
    assert_eq!(audio::frames(MAX_ENCODER_SAMPLES + 1), audio::MAX_FRAMES + 1);
    assert_eq!(MAX_AUDIO_SAMPLES, 28_800_000);
}

#[test]
fn timestamps_round_to_tenths_without_60_seconds_rollover() {
    assert_eq!(format_timestamp(-1.2), "00:00.0");
    assert_eq!(format_timestamp(0.0), "00:00.0");
    assert_eq!(format_timestamp(59.94), "00:59.9");
    assert_eq!(format_timestamp(59.99), "01:00.0");
    assert_eq!(format_timestamp(125.26), "02:05.3");
    assert_eq!(format_timestamp(1_800.0), "30:00.0");
    assert_eq!(format_span_prefix(0.0, 59.99), "[00:00.0\u{2013}01:00.0]");
}

#[test]
fn empty_and_overlong_audio_are_refused() {
    assert_eq!(cut_audio_samples(&[], None, None), Err(WindowError::EmptyAudio));
    let too_long = vec![0.0f32; MAX_AUDIO_SAMPLES + 1];
    assert_eq!(
        cut_audio_samples(&too_long, None, None),
        Err(WindowError::AudioTooLong {
            samples: MAX_AUDIO_SAMPLES + 1,
            max_samples: MAX_AUDIO_SAMPLES,
        })
    );
}

#[test]
fn short_clip_uses_single_span_unless_beats_and_window_s_are_both_given() {
    let rate = audio::RATE as usize;
    let samples = vec![0.01f32; 8 * rate];

    // No beats, no window_s -> single span.
    let w = cut_audio_samples(&samples, None, None).unwrap();
    assert_eq!(w.len(), 1);
    assert_eq!((w[0].start_sample, w[0].end_sample), (0, samples.len()));
    assert_eq!(w[0].prefix, "[00:00.0\u{2013}00:08.0]");
    assert_eq!(w[0].rows, audio::mel(&samples));

    // window_s without beats -> still single span.
    let w = cut_audio_samples(&samples, Some(5.0), None).unwrap();
    assert_eq!(w.len(), 1);

    // beats without window_s -> still single span.
    let w = cut_audio_samples(&samples, None, Some(&[3.0, 4.5, 6.0])).unwrap();
    assert_eq!(w.len(), 1);

    // Both non-empty beats and window_s -> beat-snapped section windows.
    let w = cut_audio_samples(&samples, Some(5.0), Some(&[2.4, 2.5, 4.2, 5.1])).unwrap();
    assert_eq!(w.len(), 2);
    assert_eq!((w[0].start_sample, w[0].end_sample), (0, (4.2 * rate as f64) as usize));
    assert_eq!(
        (w[1].start_sample, w[1].end_sample),
        ((4.2 * rate as f64) as usize, samples.len())
    );
}

#[test]
fn beat_snap_picks_latest_beat_in_half_to_full_window() {
    let rate = audio::RATE as usize;
    let samples = vec![0.0f32; 12 * rate];
    // target_s = 6.0 -> search [3.0, 6.0]. Beats: 2.99 (too early), 3.0 (in), 4.7 (in, latest), 6.01 (too late).
    let beats = [2.99, 3.0, 4.7, 6.01];
    let w = cut_audio_samples(&samples, Some(6.0), Some(&beats)).unwrap();
    assert_eq!(w.len(), 3);
    assert_eq!(w[0].end_sample, (4.7 * rate as f64) as usize);
    // Next cursor is 4.7 -> search [7.7, 10.7]. No beat in range -> silence snap on all zeros picks latest hop frame
    // ending at 4.7 + 6.0 = 10.7 s.
    assert_eq!(w[1].start_sample, (4.7 * rate as f64) as usize);
    assert_eq!(w[1].end_sample, (10.7 * rate as f64) as usize);
    assert_eq!(w[2].end_sample, samples.len());

    // Lower boundary check: beat exactly at 0.5 * target_s (3.0) is included; beat solely at 2.9 is excluded.
    let w_low = cut_audio_samples(&samples, Some(6.0), Some(&[2.9, 3.0])).unwrap();
    assert_eq!(w_low[0].end_sample, 3 * rate);
    let w_excl = cut_audio_samples(&samples, Some(6.0), Some(&[2.9])).unwrap();
    assert_eq!(w_excl[0].end_sample, 6 * rate);
}

#[test]
fn silence_snap_picks_lowest_energy_hop_and_breaks_ties_by_latest_frame() {
    let rate = audio::RATE as usize;
    let target_s = 6.0;
    let max_win = (target_s * rate as f64) as usize;
    let search_start = ((target_s - SILENCE_SEARCH_S) * rate as f64) as usize;

    // Fill with loud signal, then carve two equal-quiet 160-sample hops inside [4.0 s, 6.0 s].
    let mut samples = vec![0.5f32; 8 * rate];
    let early_hop = search_start + 10 * audio::HOP;
    let late_hop = search_start + 50 * audio::HOP;
    for s in &mut samples[early_hop..early_hop + audio::HOP] {
        *s = 0.01;
    }
    for s in &mut samples[late_hop..late_hop + audio::HOP] {
        *s = 0.01;
    }

    // Trigger multi-window with a beat strictly outside [3.0, 6.0] so beat snap falls back to silence snap.
    let w = cut_audio_samples(&samples, Some(target_s), Some(&[1.0])).unwrap();
    assert_eq!(w.len(), 2);
    assert_eq!(w[0].end_sample, late_hop + audio::HOP);
    assert!(w[0].end_sample <= max_win);

    // Make the earlier hop strictly quieter -> it must win over the later hop.
    for s in &mut samples[early_hop..early_hop + audio::HOP] {
        *s = 0.0;
    }
    let w2 = cut_audio_samples(&samples, Some(target_s), Some(&[1.0])).unwrap();
    assert_eq!(w2[0].end_sample, early_hop + audio::HOP);
}

#[test]
fn window_wav_decodes_and_windows_once() {
    let rate = audio::RATE as usize;
    let pcm: Vec<i16> = (0..(8 * rate)).map(|i| ((i % 100) as i16) * 10).collect();
    let wav = make_wav_16k_mono_i16(&pcm);
    let (windows, resampled) = window_wav(&wav, Some(5.0), Some(&[4.0])).unwrap();
    assert!(!resampled);
    assert_eq!(windows.len(), 2);
    assert_eq!(windows[0].end_sample, 4 * rate);
    assert_eq!(windows[1].end_sample, 8 * rate);
}

#[test]
fn video_windowing_refuses_invalid_inputs_and_overlong_duration() {
    let frames = vec![solid_frame(32, 32, 128); 4];
    let indices = vec![0, 1, 2, 3];
    assert!(matches!(
        window_video_decoded(&frames, &indices, 4, 0.0, None),
        Err(WindowError::Media(_))
    ));
    assert!(matches!(
        window_video_decoded(&frames, &indices, 4, f64::NAN, None),
        Err(WindowError::Media(_))
    ));
    assert!(matches!(
        window_video_decoded(&[], &[], 0, 2.0, None),
        Err(WindowError::Media(_))
    ));
    assert!(matches!(
        window_video_decoded(&frames, &[0, 1], 4, 2.0, None),
        Err(WindowError::Media(_))
    ));
    assert!(matches!(
        window_video_decoded(&frames, &indices, (MAX_AUDIO_SECONDS as usize + 1) * 2, 2.0, None),
        Err(WindowError::VideoTooLong {
            max_seconds: MAX_AUDIO_SECONDS,
            ..
        })
    ));
    let long_sound = vec![0.0f32; MAX_AUDIO_SAMPLES + 1];
    assert!(matches!(
        window_video_decoded(&frames, &indices, 4, 2.0, Some(&long_sound)),
        Err(WindowError::AudioTooLong {
            max_samples: MAX_AUDIO_SAMPLES,
            ..
        })
    ));
}

#[test]
fn short_video_soundtrack_matches_video_sound_bounds() {
    let frames = vec![solid_frame(32, 32, 64); 6];
    let indices = vec![0, 2, 4, 6, 8, 10];
    let fps = 2.0;
    let sound = vec![0.05f32; 6 * audio::RATE as usize];

    let no_sound = window_video_decoded(&frames, &indices, 11, fps, None).unwrap();
    assert_eq!(no_sound.audio_windows, 0);
    assert_eq!(no_sound.pair_audio.len(), no_sound.pairs.len());
    assert!(no_sound.pair_audio.iter().all(Vec::is_empty));

    let got = window_video_decoded(&frames, &indices, 11, fps, Some(&sound)).unwrap();
    assert_eq!(got.audio_windows, 1);
    assert_eq!(got.pairs.len(), 3);
    let expected_times: Vec<String> = video::timestamps(&indices, fps)
        .into_iter()
        .map(video::time_text)
        .collect();
    assert_eq!(got.times, expected_times);

    let expected_clip = Arc::new(audio::mel(&sound));
    let expected_bounds = video::sound_bounds(&indices, fps, expected_clip.positions());
    for k in 0..got.pairs.len() {
        let runs = &got.pair_audio[k];
        if expected_bounds[k + 1] > expected_bounds[k] {
            assert_eq!(runs.len(), 1);
            assert_eq!(runs[0].start, expected_bounds[k]);
            assert_eq!(runs[0].count, expected_bounds[k + 1] - expected_bounds[k]);
            assert_eq!(runs[0].clip, expected_clip);
        } else {
            assert!(runs.is_empty());
        }
    }
}

#[test]
fn long_audio_past_encoder_cap_splits_cleanly() {
    let total = MAX_ENCODER_SAMPLES + 160;
    let samples = vec![0.0f32; total];
    let windows = cut_audio_samples(&samples, Some(40.0), None).unwrap();
    assert!(windows.len() >= 2);
    assert_eq!(windows.first().unwrap().start_sample, 0);
    assert_eq!(windows.last().unwrap().end_sample, total);
    for w in &windows {
        assert!(w.rows.frames <= audio::MAX_FRAMES);
    }
    for pair in windows.windows(2) {
        assert_eq!(pair[0].end_sample, pair[1].start_sample);
    }
}

#[test]
fn long_video_soundtrack_splits_into_multiple_encoder_safe_windows() {
    // 180 s at 2 fps = 360 frames, 180 pairs; sound exceeds MAX_ENCODER_SAMPLES (163.855 s).
    let fps = 2.0;
    let total_s = 180usize;
    let total_frames = total_s * 2;
    let indices: Vec<usize> = (0..total_frames).step_by(30).collect(); // 12 sampled frames -> 6 pairs (30 s each)
    let frames: Vec<Rgb> = indices.iter().map(|_| solid_frame(32, 32, 90)).collect();
    let sound = vec![0.0f32; total_s * audio::RATE as usize];

    let got = window_video_decoded(&frames, &indices, total_frames, fps, Some(&sound)).unwrap();
    assert!(
        got.audio_windows >= 2,
        "expected >= 2 audio windows, got {}",
        got.audio_windows
    );
    assert_eq!(got.pair_audio.len(), got.pairs.len());
    let mut total_runs = 0usize;
    for runs in &got.pair_audio {
        for run in runs {
            assert!(run.count > 0);
            assert!(run.clip.frames <= audio::MAX_FRAMES);
            assert!(run.start + run.count <= run.clip.positions());
            total_runs += 1;
        }
    }
    assert!(total_runs >= got.pairs.len());
}

#[test]
fn split_windowed_video_keeps_short_and_bounds_long_and_single_pair_videos() {
    use nagaya_family_lfm3::media::window::{DEFAULT_MAX_VIDEO_WINDOW_POSITIONS, split_windowed_video};

    // Short single-window video stays intact as 1 VideoWindow.
    let frames = vec![solid_frame(32, 32, 64); 4];
    let indices = vec![0, 2, 4, 6];
    let sound = vec![0.05f32; 4 * audio::RATE as usize];
    let short = window_video_decoded(&frames, &indices, 8, 2.0, Some(&sound)).unwrap();
    let short_total = short.total_positions();
    let short_windows = split_windowed_video(short.clone(), 4.0, DEFAULT_MAX_VIDEO_WINDOW_POSITIONS);
    assert_eq!(short_windows.len(), 1);
    assert_eq!(short_windows[0].video, short);
    assert_eq!(short_windows[0].video.total_positions(), short_total);

    // 30-minute synthetic video: 192 pairs * 64 visual positions (12,288) + 22,500 audio positions (34,788 > 32,768).
    let num_pairs = 192usize;
    let fake_pair = nagaya_family_lfm3::media::ImageRows {
        grid: [1, 16, 16],
        values: Vec::new(),
    };
    assert_eq!(fake_pair.positions(), 64);
    let long_clip = Arc::new(audio::AudioRows {
        frames: 8 * 120,
        values: Vec::new(),
    });
    let mut times = Vec::with_capacity(num_pairs);
    let mut pairs = Vec::with_capacity(num_pairs);
    let mut pair_audio = Vec::with_capacity(num_pairs);
    for k in 0..num_pairs {
        let sec = k as f64 * (1_800.0 / num_pairs as f64);
        times.push(video::time_text(sec));
        pairs.push(fake_pair.clone());
        let audio_count = if k + 1 == num_pairs {
            22_500 - 117 * (num_pairs - 1)
        } else {
            117
        };
        pair_audio.push(vec![video::AudioRun {
            clip: Arc::clone(&long_clip),
            start: 0,
            count: audio_count,
        }]);
    }
    let long_video = nagaya_family_lfm3::media::window::WindowedVideo {
        times,
        pairs,
        pair_audio,
        audio_windows: 12,
    };
    let expected_audio: usize = 22_500;
    let slices = split_windowed_video(long_video, 1_800.0, DEFAULT_MAX_VIDEO_WINDOW_POSITIONS);
    assert!(slices.len() >= 5, "expected >= 5 slices, got {}", slices.len());
    let mut seen_audio = 0usize;
    let mut prev_start = 0.0f64;
    for s in &slices {
        let pos = s.video.total_positions();
        assert!(
            pos <= DEFAULT_MAX_VIDEO_WINDOW_POSITIONS,
            "slice exceeded cap: {pos} > {DEFAULT_MAX_VIDEO_WINDOW_POSITIONS}"
        );
        assert!(s.start_s >= prev_start && s.end_s >= s.start_s);
        prev_start = s.start_s;
        for runs in &s.video.pair_audio {
            for r in runs {
                seen_audio += r.count;
            }
        }
    }
    assert_eq!(seen_audio, expected_audio);
    assert_eq!(slices.first().unwrap().start_s, 0.0);
    assert!((slices.last().unwrap().end_s - 1_800.0).abs() < 1e-6);

    // Single-pair video carrying 11 audio runs of 2,048 positions each (22,528 > 8,192).
    let big_clip = Arc::new(audio::AudioRows {
        frames: 8 * 2_048,
        values: Vec::new(),
    });
    let runs: Vec<video::AudioRun> = (0..11)
        .map(|_| video::AudioRun {
            clip: Arc::clone(&big_clip),
            start: 0,
            count: 2_048,
        })
        .collect();
    let single_pair = nagaya_family_lfm3::media::window::WindowedVideo {
        times: vec![video::time_text(0.0)],
        pairs: vec![fake_pair],
        pair_audio: vec![runs],
        audio_windows: 11,
    };
    let single_slices = split_windowed_video(single_pair, 1_800.0, DEFAULT_MAX_VIDEO_WINDOW_POSITIONS);
    assert!(single_slices.len() >= 3);
    let mut single_audio = 0usize;
    for s in &single_slices {
        assert!(s.video.total_positions() <= DEFAULT_MAX_VIDEO_WINDOW_POSITIONS);
        for pr in &s.video.pair_audio {
            for r in pr {
                single_audio += r.count;
            }
        }
    }
    assert_eq!(single_audio, 11 * 2_048);
}
