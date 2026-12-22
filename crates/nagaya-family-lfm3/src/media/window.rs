//! Deterministic host-side media windowing for `POST /nagaya/v1/analysis/summarize` (spec 11.20).
//!
//! Splits long audio clips (up to 1,800 s / 30 min) and long video soundtracks into in-memory [`AudioRows`] spans
//! that fit inside the audio encoder's single-span cap ([`audio::MAX_FRAMES`]), writing no temporary objects.

use std::fmt;
use std::sync::Arc;

use super::{AudioRows, ImageRows, MediaError, audio, image, video};

/// Maximum duration of audio or video accepted by summarize, in seconds (30 minutes).
pub const MAX_AUDIO_SECONDS: u32 = 1_800;

/// Maximum number of 16 kHz mono samples accepted by summarize (28,800,000).
pub const MAX_AUDIO_SAMPLES: usize = MAX_AUDIO_SECONDS as usize * audio::RATE as usize;

/// Shortest allowed target window length, in seconds.
pub const MIN_WINDOW_S: f64 = 5.0;

/// Longest allowed target window length, in seconds.
pub const MAX_WINDOW_S: f64 = 40.0;

/// Default target window length when windowing triggers, in seconds.
pub const DEFAULT_WINDOW_S: f64 = 30.0;

/// Trailing search range for silence-snapped cuts, in seconds.
pub const SILENCE_SEARCH_S: f64 = 2.0;

/// Exact sample ceiling where `audio::frames(samples) <= audio::MAX_FRAMES` (2,621,680 samples).
pub const MAX_ENCODER_SAMPLES: usize = audio::N_FFT + (audio::MAX_FRAMES - 1) * audio::HOP;

/// One deterministic audio window and its prepared mel rows.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioWindow {
    pub start_sample: usize,
    pub end_sample: usize,
    pub start_s: f64,
    pub end_s: f64,
    /// Span prefix formatted as `[mm:ss.t–mm:ss.t]` (en-dash).
    pub prefix: String,
    pub rows: AudioRows,
}

/// Default position cap per video window slice so long videos fit comfortably inside Map-Reduce chunks.
pub const DEFAULT_MAX_VIDEO_WINDOW_POSITIONS: usize = 8_192;

/// Minimum allowed cap per video window slice (fits one 2,048-position frame pair plus one 2,048-position audio run).
pub const MIN_VIDEO_WINDOW_POSITIONS: usize = 4_096;

/// Prepared video frame pairs and windowed soundtrack runs aligned to `<t seconds>` pair markers.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowedVideo {
    pub times: Vec<String>,
    pub pairs: Vec<ImageRows>,
    pub pair_audio: Vec<Vec<video::AudioRun>>,
    pub audio_windows: usize,
}

impl WindowedVideo {
    /// Total multimodal positions (visual pairs plus soundtrack runs) carried by this video slice.
    pub fn total_positions(&self) -> usize {
        self.pairs
            .iter()
            .zip(&self.pair_audio)
            .map(|(pair, runs)| pair.positions() + runs.iter().map(|r| r.count).sum::<usize>())
            .sum()
    }
}

/// One bounded, time-tagged video slice ready for Map-Reduce summarization and citation attribution.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoWindow {
    pub start_s: f64,
    pub end_s: f64,
    /// Span prefix formatted as `[mm:ss.t–mm:ss.t]` (en-dash).
    pub prefix: String,
    pub video: WindowedVideo,
}

/// Why audio or video windowing refused an input.
#[derive(Clone, Debug, PartialEq)]
pub enum WindowError {
    EmptyAudio,
    AudioTooLong { samples: usize, max_samples: usize },
    VideoTooLong { duration_s: f64, max_seconds: u32 },
    Media(MediaError),
}

impl fmt::Display for WindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WindowError::EmptyAudio => {
                write!(f, "holds no audio samples. Send a non-empty WAV clip")
            }
            WindowError::AudioTooLong { samples, max_samples } => write!(
                f,
                "is {:.1} s ({samples} samples at {} Hz), exceeding the {MAX_AUDIO_SECONDS} s ({max_samples} samples) \
                 limit. Send a shorter clip",
                *samples as f64 / f64::from(audio::RATE),
                audio::RATE,
            ),
            WindowError::VideoTooLong {
                duration_s,
                max_seconds,
            } => write!(
                f,
                "is {duration_s:.1} s long, exceeding the {max_seconds} s limit. Send a shorter video"
            ),
            WindowError::Media(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for WindowError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WindowError::Media(err) => Some(err),
            _ => None,
        }
    }
}

impl From<MediaError> for WindowError {
    fn from(err: MediaError) -> Self {
        WindowError::Media(err)
    }
}

/// Format a timestamp in seconds as `mm:ss.t`, rounding to integer tenths so `59.99` formats as `01:00.0`.
pub fn format_timestamp(seconds: f64) -> String {
    let tenths = (seconds.max(0.0) * 10.0).round() as u64;
    let mins = tenths / 600;
    let secs = (tenths % 600) / 10;
    let tenth = tenths % 10;
    format!("{mins:02}:{secs:02}.{tenth}")
}

/// Format a span prefix as `[mm:ss.t–mm:ss.t]` using an en-dash (`\u{2013}`).
pub fn format_span_prefix(start_s: f64, end_s: f64) -> String {
    format!("[{}\u{2013}{}]", format_timestamp(start_s), format_timestamp(end_s))
}

fn push_audio_window(out: &mut Vec<AudioWindow>, samples: &[f32], start: usize, end: usize) {
    let rows = audio::mel(&samples[start..end]);
    assert!(
        rows.frames <= audio::MAX_FRAMES,
        "window {start}..{end} produced {} mel frames (max {})",
        rows.frames,
        audio::MAX_FRAMES
    );
    let rate = f64::from(audio::RATE);
    let start_s = start as f64 / rate;
    let end_s = end as f64 / rate;
    out.push(AudioWindow {
        start_sample: start,
        end_sample: end,
        start_s,
        end_s,
        prefix: format_span_prefix(start_s, end_s),
        rows,
    });
}

fn pick_beat_cut(cursor: usize, cursor_s: f64, target_s: f64, max_win: usize, beats: Option<&[f64]>) -> Option<usize> {
    let beats = beats.filter(|b| !b.is_empty())?;
    let lo = cursor_s + 0.5 * target_s;
    let hi = cursor_s + target_s;
    let rate = f64::from(audio::RATE);
    let latest = beats
        .iter()
        .copied()
        .filter(|&t| t >= lo && t <= hi)
        .max_by(f64::total_cmp)?;
    Some(((latest * rate).round() as usize).clamp(cursor + 1, cursor + max_win))
}

fn pick_silence_cut(samples: &[f32], cursor: usize, cursor_s: f64, target_s: f64, max_win: usize) -> usize {
    let rate = f64::from(audio::RATE);
    let search_start_s = (cursor_s + target_s - SILENCE_SEARCH_S).max(cursor_s);
    let search_start_sample = (search_start_s * rate).round() as usize;
    let k_start = search_start_sample.saturating_sub(cursor).div_ceil(audio::HOP);
    let limit = cursor + max_win;

    let mut s = cursor + k_start * audio::HOP;
    let mut best_energy = f64::INFINITY;
    let mut best_cut = None;
    while s + audio::HOP <= limit {
        let energy: f64 = samples[s..s + audio::HOP]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        // Break equal-energy ties by taking the latest frame so windows stay as full as possible.
        if energy <= best_energy {
            best_energy = energy;
            best_cut = Some(s + audio::HOP);
        }
        s += audio::HOP;
    }
    best_cut.unwrap_or(limit)
}

/// Split 16 kHz mono PCM samples into deterministic mel-row windows.
///
/// Clips fitting within [`audio::MAX_FRAMES`] enter as one span unless both non-empty `beats` and `window_s` ask
/// for section windows. Longer clips cut at the latest beat in `[cursor + 0.5 * target_s, cursor + target_s]` when
/// available, otherwise at the minimum-energy 160-sample hop frame in
/// `[(cursor + target_s - SILENCE_SEARCH_S).max(cursor), cursor + target_s]` (ties broken by the latest frame).
pub fn cut_audio_samples(
    samples: &[f32],
    window_s: Option<f64>,
    beats: Option<&[f64]>,
) -> Result<Vec<AudioWindow>, WindowError> {
    if samples.is_empty() {
        return Err(WindowError::EmptyAudio);
    }
    if samples.len() > MAX_AUDIO_SAMPLES {
        return Err(WindowError::AudioTooLong {
            samples: samples.len(),
            max_samples: MAX_AUDIO_SAMPLES,
        });
    }

    let beat_section_request = beats.is_some_and(|b| !b.is_empty()) && window_s.is_some();
    if audio::frames(samples.len()) <= audio::MAX_FRAMES && !beat_section_request {
        let mut out = Vec::with_capacity(1);
        push_audio_window(&mut out, samples, 0, samples.len());
        return Ok(out);
    }

    let rate = f64::from(audio::RATE);
    let target_s = window_s.unwrap_or(DEFAULT_WINDOW_S).clamp(MIN_WINDOW_S, MAX_WINDOW_S);
    let max_win = ((target_s * rate).round() as usize).clamp(audio::HOP, MAX_ENCODER_SAMPLES);

    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < samples.len() {
        let cut = if samples.len() - cursor <= max_win {
            samples.len()
        } else {
            let cursor_s = cursor as f64 / rate;
            pick_beat_cut(cursor, cursor_s, target_s, max_win, beats)
                .unwrap_or_else(|| pick_silence_cut(samples, cursor, cursor_s, target_s, max_win))
        };
        push_audio_window(&mut out, samples, cursor, cut);
        cursor = cut;
    }
    Ok(out)
}

/// Decode and resample a WAV once via [`audio::clip_samples`], then window it with [`cut_audio_samples`].
/// Returns the windows and whether the resampler produced the samples.
pub fn window_wav(
    bytes: &[u8],
    window_s: Option<f64>,
    beats: Option<&[f64]>,
) -> Result<(Vec<AudioWindow>, bool), WindowError> {
    let (samples, resampled) = audio::clip_samples(bytes)?;
    let windows = cut_audio_samples(&samples, window_s, beats)?;
    Ok((windows, resampled))
}

fn attach_short_sound(
    indices: &[usize],
    fps: f64,
    num_pairs: usize,
    sound: &[f32],
) -> (Vec<Vec<video::AudioRun>>, usize) {
    let clip = Arc::new(audio::mel(sound));
    let bounds = video::sound_bounds(indices, fps, clip.positions());
    let mut pair_audio = vec![Vec::new(); num_pairs];
    for (k, runs) in pair_audio.iter_mut().enumerate() {
        if bounds[k + 1] > bounds[k] {
            runs.push(video::AudioRun {
                clip: Arc::clone(&clip),
                start: bounds[k],
                count: bounds[k + 1] - bounds[k],
            });
        }
    }
    (pair_audio, 1)
}

fn attach_long_sound(
    indices: &[usize],
    fps: f64,
    num_pairs: usize,
    sound: &[f32],
) -> (Vec<Vec<video::AudioRun>>, usize) {
    let rate = f64::from(audio::RATE);
    let last_index = *indices.last().expect("frames is non-empty");
    let mut pair_starts = Vec::with_capacity(num_pairs + 1);
    for k in 0..num_pairs {
        let frame_idx = indices.get(2 * k).copied().unwrap_or(last_index);
        let sample = ((frame_idx as f64 / fps * rate).round_ties_even() as usize).min(sound.len());
        pair_starts.push(sample);
    }
    pair_starts[0] = 0;
    for k in 1..num_pairs {
        pair_starts[k] = pair_starts[k].max(pair_starts[k - 1]);
    }
    pair_starts.push(sound.len());

    let mut pair_audio: Vec<Vec<video::AudioRun>> = vec![Vec::new(); num_pairs];
    let mut audio_windows = 0usize;
    let mut p0 = 0usize;
    while p0 < num_pairs {
        let s0 = pair_starts[p0];
        if pair_starts[p0 + 1] - s0 > MAX_ENCODER_SAMPLES {
            let pair_end = pair_starts[p0 + 1];
            let mut sub = s0;
            while sub < pair_end {
                let sub_end = (sub + MAX_ENCODER_SAMPLES).min(pair_end);
                let clip = Arc::new(audio::mel(&sound[sub..sub_end]));
                assert!(clip.frames <= audio::MAX_FRAMES);
                let count = clip.positions();
                if count > 0 {
                    pair_audio[p0].push(video::AudioRun { clip, start: 0, count });
                }
                audio_windows += 1;
                sub = sub_end;
            }
            p0 += 1;
            continue;
        }

        let mut p1 = p0 + 1;
        while p1 < num_pairs && pair_starts[p1 + 1] - s0 <= MAX_ENCODER_SAMPLES {
            p1 += 1;
        }
        let s1 = pair_starts[p1];
        if s1 > s0 {
            let clip = Arc::new(audio::mel(&sound[s0..s1]));
            assert!(clip.frames <= audio::MAX_FRAMES);
            let positions = clip.positions();
            let mut bounds = Vec::with_capacity(p1 - p0 + 1);
            bounds.push(0);
            for &start_sample in &pair_starts[p0 + 1..p1] {
                let rel_s = (start_sample - s0) as f64 / rate;
                let bound = positions.min((rel_s / video::SECONDS_PER_ROW).round_ties_even() as usize);
                bounds.push(bound);
            }
            bounds.push(positions);
            for i in 1..bounds.len() {
                bounds[i] = bounds[i].max(bounds[i - 1]);
            }
            for k in p0..p1 {
                let start = bounds[k - p0];
                let end = bounds[k - p0 + 1];
                if end > start {
                    pair_audio[k].push(video::AudioRun {
                        clip: Arc::clone(&clip),
                        start,
                        count: end - start,
                    });
                }
            }
            audio_windows += 1;
        }
        p0 = p1;
    }

    (pair_audio, audio_windows)
}

/// Window an already-decoded video without invoking `ffmpeg`.
///
/// Soundtracks fitting within [`audio::MAX_FRAMES`] use a single [`audio::mel`] clip and [`video::sound_bounds`],
/// matching `Lfm3Family::video_rows` bit-for-bit. Longer soundtracks split into consecutive encoder-safe windows
/// aligned to frame-pair start samples.
pub fn window_video_decoded(
    frames: &[image::Rgb],
    indices: &[usize],
    total_frames: usize,
    fps: f64,
    sound: Option<&[f32]>,
) -> Result<WindowedVideo, WindowError> {
    if !(fps.is_finite() && fps > 0.0) {
        return Err(WindowError::Media(MediaError::Video(format!(
            "its frame rate is {fps}, not a positive finite number"
        ))));
    }
    if frames.is_empty() {
        return Err(WindowError::Media(MediaError::Video(
            "it has no decoded frames".to_string(),
        )));
    }
    if indices.len() != frames.len() {
        return Err(WindowError::Media(MediaError::Video(format!(
            "it has {} frame indices for {} decoded frames",
            indices.len(),
            frames.len()
        ))));
    }
    let duration_s = total_frames as f64 / fps;
    if duration_s > f64::from(MAX_AUDIO_SECONDS) {
        return Err(WindowError::VideoTooLong {
            duration_s,
            max_seconds: MAX_AUDIO_SECONDS,
        });
    }
    if let Some(s) = sound
        && s.len() > MAX_AUDIO_SAMPLES
    {
        return Err(WindowError::AudioTooLong {
            samples: s.len(),
            max_samples: MAX_AUDIO_SAMPLES,
        });
    }

    let first = &frames[0];
    let (height, width) = video::smart_resize(frames.len(), first.height, first.width)?;
    video::limits(height, width, None)?;
    let resized = video::resize_frames(frames, height, width);
    let pairs = video::pair_rows(&resized);
    let times = video::timestamps(indices, fps)
        .into_iter()
        .map(video::time_text)
        .collect();

    let (pair_audio, audio_windows) = match sound {
        None | Some([]) => (vec![Vec::new(); pairs.len()], 0),
        Some(s) if audio::frames(s.len()) <= audio::MAX_FRAMES => attach_short_sound(indices, fps, pairs.len(), s),
        Some(s) => attach_long_sound(indices, fps, pairs.len(), s),
    };

    Ok(WindowedVideo {
        times,
        pairs,
        pair_audio,
        audio_windows,
    })
}

fn parse_time_text(label: &str) -> f64 {
    label
        .trim()
        .trim_start_matches('<')
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0)
}

fn push_video_window(
    out: &mut Vec<VideoWindow>,
    start_s: f64,
    end_s: f64,
    times: Vec<String>,
    pairs: Vec<ImageRows>,
    pair_audio: Vec<Vec<video::AudioRun>>,
) {
    let audio_windows = usize::from(pair_audio.iter().any(|runs| !runs.is_empty()));
    let end_s = end_s.max(start_s);
    out.push(VideoWindow {
        start_s,
        end_s,
        prefix: format_span_prefix(start_s, end_s),
        video: WindowedVideo {
            times,
            pairs,
            pair_audio,
            audio_windows,
        },
    });
}

/// Split a [`WindowedVideo`] into bounded [`VideoWindow`] slices whose [`WindowedVideo::total_positions`] stays
/// `<= max_positions.max(MIN_VIDEO_WINDOW_POSITIONS)`.
///
/// Short single-window videos already within the position cap stay intact as one slice.
pub fn split_windowed_video(windowed: WindowedVideo, duration_s: f64, max_positions: usize) -> Vec<VideoWindow> {
    let cap = max_positions.max(MIN_VIDEO_WINDOW_POSITIONS);
    let last_t = windowed.times.last().map_or(0.0, |t| parse_time_text(t));
    let total_end_s = duration_s.max(last_t);
    if windowed.audio_windows <= 1 && windowed.total_positions() <= cap {
        return vec![VideoWindow {
            start_s: 0.0,
            end_s: total_end_s,
            prefix: format_span_prefix(0.0, total_end_s),
            video: windowed,
        }];
    }

    let n = windowed.pairs.len();
    let mut pair_starts = Vec::with_capacity(n);
    for (k, time) in windowed.times.iter().enumerate() {
        let parsed = if k == 0 { 0.0 } else { parse_time_text(time) };
        let prev = pair_starts.last().copied().unwrap_or(0.0);
        pair_starts.push(parsed.max(prev));
    }

    let mut out = Vec::new();
    let mut cur_times = Vec::new();
    let mut cur_pairs = Vec::new();
    let mut cur_audio = Vec::new();
    let mut cur_pos = 0usize;
    let mut cur_start = 0.0f64;

    let WindowedVideo {
        times,
        pairs,
        pair_audio,
        ..
    } = windowed;

    for (k, ((time, pair), runs)) in times
        .into_iter()
        .zip(pairs.into_iter())
        .zip(pair_audio.into_iter())
        .enumerate()
    {
        let p_start = pair_starts[k];
        let p_end = if k + 1 < n {
            pair_starts[k + 1].max(p_start)
        } else {
            total_end_s.max(p_start)
        };
        let vis_pos = pair.positions();
        let audio_pos: usize = runs.iter().map(|r| r.count).sum();
        let pair_total = vis_pos + audio_pos;

        if pair_total <= cap {
            if !cur_pairs.is_empty() && cur_pos + pair_total > cap {
                push_video_window(
                    &mut out,
                    cur_start,
                    p_start,
                    std::mem::take(&mut cur_times),
                    std::mem::take(&mut cur_pairs),
                    std::mem::take(&mut cur_audio),
                );
                cur_pos = 0;
            }
            if cur_pairs.is_empty() {
                cur_start = p_start;
            }
            cur_times.push(time);
            cur_pairs.push(pair);
            cur_audio.push(runs);
            cur_pos += pair_total;
            continue;
        }

        if !cur_pairs.is_empty() {
            push_video_window(
                &mut out,
                cur_start,
                p_start,
                std::mem::take(&mut cur_times),
                std::mem::take(&mut cur_pairs),
                std::mem::take(&mut cur_audio),
            );
            cur_pos = 0;
        }

        // Split oversized single pair's audio runs across sub-slices repeating the pair frame.
        let run_cap = cap.saturating_sub(vis_pos).max(1);
        let mut sub_runs = Vec::new();
        let mut sub_audio_pos = 0usize;
        let mut elapsed_audio = 0usize;
        let denom = audio_pos.max(1) as f64;
        for run in runs {
            let mut offset = 0usize;
            while offset < run.count {
                if !sub_runs.is_empty() && sub_audio_pos >= run_cap {
                    let s0 = p_start + (p_end - p_start) * (elapsed_audio as f64 / denom);
                    elapsed_audio += sub_audio_pos;
                    let s1 = p_start + (p_end - p_start) * (elapsed_audio as f64 / denom);
                    push_video_window(
                        &mut out,
                        s0,
                        s1,
                        vec![time.clone()],
                        vec![pair.clone()],
                        vec![std::mem::take(&mut sub_runs)],
                    );
                    sub_audio_pos = 0;
                }
                let room = run_cap.saturating_sub(sub_audio_pos).max(1);
                let take = (run.count - offset).min(room);
                sub_runs.push(video::AudioRun {
                    clip: Arc::clone(&run.clip),
                    start: run.start + offset,
                    count: take,
                });
                sub_audio_pos += take;
                offset += take;
            }
        }
        if !sub_runs.is_empty() || audio_pos == 0 {
            let s0 = p_start + (p_end - p_start) * (elapsed_audio as f64 / denom);
            push_video_window(&mut out, s0, p_end, vec![time], vec![pair], vec![sub_runs]);
        }
    }

    if !cur_pairs.is_empty() {
        push_video_window(&mut out, cur_start, total_end_s, cur_times, cur_pairs, cur_audio);
    }
    out
}

/// Decode a video via `ffmpeg` and window its frame pairs and soundtrack.
#[cfg(feature = "video")]
pub fn window_video(bytes: &[u8]) -> Result<WindowedVideo, WindowError> {
    let decoded = super::decode::decode(bytes)?;
    window_video_decoded(
        &decoded.frames,
        &decoded.indices,
        decoded.total,
        decoded.fps,
        decoded.sound.as_deref(),
    )
}

/// Decode a video via `ffmpeg` and split it into bounded [`VideoWindow`] slices.
#[cfg(feature = "video")]
pub fn window_video_with_limit(bytes: &[u8], max_positions: usize) -> Result<Vec<VideoWindow>, WindowError> {
    let decoded = super::decode::decode(bytes)?;
    let duration_s = decoded.total as f64 / decoded.fps;
    let windowed = window_video_decoded(
        &decoded.frames,
        &decoded.indices,
        decoded.total,
        decoded.fps,
        decoded.sound.as_deref(),
    )?;
    Ok(split_windowed_video(windowed, duration_s, max_positions))
}
