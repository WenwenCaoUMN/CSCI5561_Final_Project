"""Generate paired audiovisual degradation conditions with FFmpeg and NumPy."""

import argparse
from fractions import Fraction
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


CONDITIONS = ("original", "visual", "audio", "dual")
VIDEO_SUFFIXES = {".mov", ".mp4"}
LOG = logging.getLogger("degradation")


def run(command):
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True)
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"{command[0]} exited with status {result.returncode}: {detail}")
    return result.stdout


def ffmpeg(*args):
    return run(["ffmpeg", "-hide_banner", "-v", "error", "-xerror", "-nostdin", *args])


def probe(path):
    return json.loads(run([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path,
    ]))


def tracks(media, kind):
    return [
        stream for stream in media["streams"]
        if stream["codec_type"] == kind and not stream["disposition"].get("attached_pic")
    ]


def packet_signature(path, selector):
    # Include presentation times and codec headers as well as compressed packet payloads.
    media = json.loads(run([
        "ffprobe", "-v", "error", "-select_streams", selector,
        "-show_streams", "-show_packets", "-show_data_hash", "SHA256",
        "-show_entries", "stream=index,codec_name,time_base,extradata_hash:packet=stream_index,pts,data_hash",
        "-of", "json", path,
    ]))
    streams = media.get("streams", [])
    packets = {stream["index"]: [] for stream in streams}
    for packet in media.get("packets", []):
        packets[packet["stream_index"]].append(packet)
    return [
        (
            stream["codec_name"],
            # HEVC decoder headers are checked separately in elementary-stream form.
            None if stream["codec_name"] == "hevc" else stream.get("extradata_hash"),
            [
                (packet["data_hash"], Fraction(packet["pts"]) * Fraction(stream["time_base"]))
                for packet in packets[stream["index"]]
            ],
        )
        for stream in streams
    ]


def decode_audio(path, stream):
    # MOV/MP4 audio packets may contain encoder padding beyond the track duration.
    rate = int(stream["sample_rate"])
    time_base = Fraction(stream["time_base"])
    duration = Fraction(stream["duration_ts"]) * time_base
    frames = round(duration * rate)
    pcm = ffmpeg(
        "-i", path, "-map", f"0:{stream['index']}", "-af", f"atrim=end_sample={frames}",
        "-c:a", "pcm_f64le", "-f", "f64le", "pipe:1",
    )
    samples = np.frombuffer(pcm, dtype="<f8")
    if frames <= 0 or samples.size != frames * stream["channels"]:
        raise ValueError(f"audio track {stream['index']} does not decode to its declared duration")
    return samples


def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples))))


def noisy_track(source, relative, stream, directory, args):
    clean = decode_audio(source, stream)
    signal_rms = rms(clean)
    if not math.isfinite(signal_rms) or signal_rms == 0:
        raise ValueError(f"SNR is undefined for silent or invalid audio track {stream['index']}")
    key = f"{args.seed}\0{relative.as_posix()}\0{stream['index']}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest(), "big")
    noise = np.random.default_rng(seed).standard_normal(clean.size)
    noise *= signal_rms * 10 ** (-args.snr_db / 20) / rms(noise)
    mixed = clean + noise
    # Give both components the same gain when the mix would otherwise clip.
    peak = float(np.max(np.abs(mixed)))
    gain = 0.999 / peak if peak > 0.999 else 1.0
    raw_path = directory / f"audio-{stream['index']}.f64"
    (mixed * gain).astype("<f8").tofile(raw_path)
    return raw_path, clean, gain


def save_video(source, destination, video, sigma):
    codec = "libx265" if video["codec_name"] == "hevc" or video.get("pix_fmt") == "yuv420p10le" else "libx264"
    encoding = ["-c:v", codec, "-preset", "fast", "-crf", "15"]
    if codec == "libx265":
        encoding += ["-tag:v", "hvc1", "-x265-params", "log-level=error:dolby-vision-profile=0"]
    ffmpeg(
        "-noautorotate", "-i", source, "-map", f"0:{video['index']}", "-map", "0:a?",
        "-c:a", "copy", *encoding, "-vf", f"gblur=sigma={sigma}:steps=3",
        "-enc_time_base:v", video["time_base"], "-fps_mode:v", "passthrough",
        "-movflags", "+faststart", "-movie_timescale", "1000000", destination,
    )


def replace_audio(source, destination, video, audio, raw_tracks, start):
    inputs = []
    maps = []
    for number, (stream, raw) in enumerate(zip(audio, raw_tracks), start=1):
        offset = float(stream["start_time"]) - start
        inputs += [
            "-itsoffset", f"{offset:.9f}", "-f", "f64le",
            "-ar", stream["sample_rate"], "-ac", str(stream["channels"]),
        ]
        if stream.get("channel_layout"):
            inputs += ["-channel_layout", stream["channel_layout"]]
        inputs += ["-i", raw[0]]
        maps += ["-map", f"{number}:a:0"]
        disposition = "+".join(flag for flag, enabled in stream["disposition"].items() if enabled)
        maps += [
            f"-map_metadata:s:a:{number - 1}", f"0:s:{stream['index']}",
            f"-disposition:a:{number - 1}", disposition or "0",
        ]
    muxer = []
    if dolby_vision(video):
        # FFmpeg writes the Dolby Vision configuration box through its MP4 muxer.
        muxer = ["-strict", "unofficial", "-f", "mp4"]
        if destination.suffix.lower() == ".mov":
            muxer += ["-brand", "qt  "]
    ffmpeg(
        "-copyts", "-start_at_zero", "-i", source, *inputs,
        "-map", f"0:{video['index']}", *maps, "-c:v", "copy",
        "-c:a", "alac", "-sample_fmt:a", "s32p", "-bits_per_raw_sample:a", "24",
        "-movflags", "+faststart", "-movie_timescale", "1000000", *muxer, destination,
    )


def display_rotation(stream):
    return next((entry["rotation"] for entry in stream.get("side_data_list", []) if "rotation" in entry), 0)


def dolby_vision(stream):
    return next((entry for entry in stream.get("side_data_list", []) if "dv_profile" in entry), None)


def hevc_hash(path):
    return ffmpeg(
        "-i", path, "-map", "0:V:0", "-c:v", "copy", "-bsf:v", "hevc_mp4toannexb",
        "-f", "hash", "-hash", "SHA256", "pipe:1",
    )


def verify_video(original, output):
    properties = (
        "width", "height", "nb_frames", "color_range",
        "color_space", "color_primaries", "color_transfer",
    )
    for key in properties:
        if original.get(key) != output.get(key):
            raise ValueError(f"output video {key} differs from the source")
    if display_rotation(original) != display_rotation(output):
        raise ValueError("output video rotation differs from the source")
    source_tick = Fraction(original["time_base"])
    source_duration = original["duration_ts"] * source_tick
    output_duration = output["duration_ts"] * Fraction(output["time_base"])
    # A camera edit list can trim the last frame by one source clock tick.
    if abs(source_duration - output_duration) > source_tick:
        raise ValueError(f"output video duration changed by {float(output_duration - source_duration):+.6f}s")


def verify_outputs(source, outputs, media, video, audio, raw_tracks, snr_db):
    clean_video = packet_signature(source, "V")
    clean_audio = packet_signature(source, "a")
    blur_video = packet_signature(outputs["visual"], "V")
    # Re-encoding can change decode order. Compare the full presentation timeline.
    if sorted(pts for _, pts in clean_video[0][2]) != sorted(pts for _, pts in blur_video[0][2]):
        raise ValueError("visual-only output changed the video frame presentation times")
    if packet_signature(outputs["visual"], "a") != clean_audio:
        raise ValueError("visual-only output did not preserve audio packet payloads and timestamps")
    if packet_signature(outputs["audio"], "V") != clean_video:
        raise ValueError("audio-only output did not preserve video packet payloads and timestamps")
    if video["codec_name"] == "hevc" and hevc_hash(outputs["audio"]) != hevc_hash(source):
        raise ValueError("audio-only output changed the HEVC elementary stream")
    if packet_signature(outputs["dual"], "V") != blur_video or blur_video == clean_video:
        raise ValueError("blurred video differs across conditions or matches the source")
    if packet_signature(outputs["dual"], "a") != packet_signature(outputs["audio"], "a"):
        raise ValueError("noisy audio differs across conditions")
    for condition in ("visual", "audio", "dual"):
        result = probe(outputs[condition])
        output_video = tracks(result, "video")[0]
        verify_video(video, output_video)
        if condition == "audio" and dolby_vision(video) != dolby_vision(output_video):
            raise ValueError("audio-only output changed Dolby Vision configuration")
        original_duration = float(media["format"]["duration"])
        duration = float(result["format"]["duration"])
        # A source edit list can trim part of the last copied audio packet.
        if abs(original_duration - duration) > 0.025:
            raise ValueError(f"{condition}: container duration changed by {duration - original_duration:+.6f}s")
        LOG.info("%s duration %.6fs (source %.6fs)", condition, duration, original_duration)
    measured_audio = tracks(probe(outputs["audio"]), "audio")
    if len(measured_audio) != len(audio):
        raise ValueError("unexpected number of noisy audio tracks")
    for original, output, (_, clean, gain) in zip(audio, measured_audio, raw_tracks):
        if any(original[key] != output[key] for key in ("sample_rate", "channels")):
            raise ValueError("output audio sample rate or channel count changed")
        samples = decode_audio(outputs["audio"], output)
        if samples.size != clean.size:
            raise ValueError("output audio duration changed")
        clean = clean * gain
        residual = rms(samples - clean)
        if residual == 0:
            raise ValueError("noise cannot be resolved at the output audio bit depth")
        measured = 20 * math.log10(rms(clean) / residual)
        if abs(measured - snr_db) > 0.1:
            raise ValueError(f"audio SNR is {measured:.3f} dB, expected {snr_db:.3f} dB")
        LOG.info("Track %s: measured SNR %.3f dB, applied gain %.6f", original["index"], measured, gain)
    LOG.info("Copied audio and video packet signatures match")


def process(source, relative, output_dir, args):
    destinations = {name: output_dir / name / relative for name in CONDITIONS}
    for path in destinations.values():
        if path.parent.resolve() != path.parent or os.path.lexists(path):
            raise ValueError(f"destination already exists or uses a symlink: {path}")
    media = probe(source)
    videos = tracks(media, "video")
    all_audio = tracks(media, "audio")
    if len(videos) != 1 or not all_audio:
        raise ValueError("four conditions require one video track and at least one audio track")
    video = videos[0]
    primary = next((stream for stream in all_audio if stream["disposition"].get("default")), all_audio[0])
    audio = all_audio if args.audio_tracks == "all" else [primary]
    omitted = [stream["codec_name"] for stream in all_audio if stream not in audio]
    if omitted:
        LOG.info("Audio and dual use primary track %s and omit alternates %s", primary["index"], omitted)

    with tempfile.TemporaryDirectory(prefix=".degrading-", dir=output_dir) as work:
        directory = Path(work)
        outputs = {name: directory / f"{name}{source.suffix.lower()}" for name in CONDITIONS}
        raw_tracks = [noisy_track(source, relative, stream, directory, args) for stream in audio]
        shutil.copyfile(source, outputs["original"])
        save_video(source, outputs["visual"], video, args.sigma)
        start = float(media["format"].get("start_time", 0))
        replace_audio(source, outputs["audio"], video, audio, raw_tracks, start)
        blur = probe(outputs["visual"])
        # The blurred file still contains the original audio tracks and stream metadata.
        blurred_audio = dict(zip((stream["index"] for stream in all_audio), tracks(blur, "audio")))
        replace_audio(
            outputs["visual"], outputs["dual"], tracks(blur, "video")[0],
            [blurred_audio[stream["index"]] for stream in audio],
            raw_tracks, float(blur["format"].get("start_time", 0)),
        )
        verify_outputs(source, outputs, media, video, audio, raw_tracks, args.snr_db)

        published = []
        try:
            for condition, path in destinations.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                # Publish without replacing an existing file, including on concurrent runs.
                os.link(outputs[condition], path)
                published.append(path)
        except OSError:
            for path in published:
                path.unlink()
            raise
    LOG.info("Saved all four conditions for %s", relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/degraded/final"))
    parser.add_argument("--sigma", type=float, default=15.0, help="Gaussian blur sigma in pixels")
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audio-tracks", choices=("all", "primary"), default="primary",
                        help="degrade all audio tracks or only the default track (first as fallback)")
    parser.add_argument("--include", type=Path, action="append", metavar="RELATIVE_PATH",
                        help="process only this clip; repeat to select multiple clips")
    args = parser.parse_args()
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        parser.error("FFmpeg and FFprobe must be on PATH")
    if not 0 < args.sigma <= 1024 or not math.isfinite(args.snr_db) or abs(args.snr_db) > 100:
        parser.error("sigma must be in (0, 1024] and SNR must be between -100 and 100 dB")
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.is_dir() or output_dir in (input_dir, *input_dir.parents):
        parser.error("choose an existing input directory and a distinct output directory")
    files = sorted(set(args.include or (
        path.relative_to(input_dir) for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES and output_dir not in path.parents
    )))
    if not files:
        parser.error(f"no MOV or MP4 clips found under {input_dir}")
    for relative in files:
        source = input_dir / relative
        if (relative.is_absolute() or ".." in relative.parts or source.resolve() != source
                or not source.is_file() or source.suffix.lower() not in VIDEO_SUFFIXES
                or output_dir in source.parents):
            parser.error(f"invalid clip path: {relative}")
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptor, log_path = tempfile.mkstemp(prefix="processing-", suffix=".log", dir=output_dir)
    os.close(descriptor)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")])
    LOG.info("Log at %s", log_path)
    LOG.info("Input %s | sigma %g | SNR %g dB | seed %d | tracks %s | %d clips",
             input_dir, args.sigma, args.snr_db, args.seed, args.audio_tracks, len(files))
    failures = 0
    for relative in files:
        LOG.info("Processing %s", relative)
        try:
            process(input_dir / relative, relative, output_dir, args)
        except (OSError, ValueError, KeyError, IndexError) as error:
            failures += 1
            LOG.error("%s: %s", relative, error)
    LOG.info("Succeeded: %d/%d. Failed: %d.", len(files) - failures, len(files), failures)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
