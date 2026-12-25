import os
import subprocess
import tempfile
import gradio as gr
from faster_whisper import WhisperModel


def run_cmd(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1500:] or "Command failed")


def format_srt_time(seconds):
    ms = int(round(seconds * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def make_clip(url, start_sec, end_sec, model_size):
    if not url or not url.strip():
        raise gr.Error("कृपया YouTube लिंक डालें।")

    start_sec = float(start_sec)
    end_sec = float(end_sec)
    if end_sec <= start_sec:
        raise gr.Error("End समय Start समय से बड़ा होना चाहिए।")

    work_dir = tempfile.mkdtemp(prefix="clip_")
    raw_video = os.path.join(work_dir, "input.mp4")
    cut_video = os.path.join(work_dir, "cut.mp4")
    srt_path = os.path.join(work_dir, "subs.srt")
    out_video = os.path.join(work_dir, "short_9x16.mp4")

    # 1. Download video
    run_cmd([
        "yt-dlp",
        "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "--merge-output-format", "mp4",
        "-o", raw_video,
        url.strip(),
    ])

    # 2. Cut segment
    duration = end_sec - start_sec
    run_cmd([
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-t", str(duration),
        "-i", raw_video,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        cut_video,
    ])

    # 3. Auto-detect language & transcribe
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(cut_video, vad_filter=True)

    lines = []
    idx = 1
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        lines.append(f"{idx}\n{format_srt_time(seg.start)} --> {format_srt_time(seg.end)}\n{text}\n")
        idx += 1

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 4. Crop to 9:16 vertical + burn captions
    vf_filter = (
        "crop=ih*9/16:ih:(iw-ih*9/16)/2:0,"
        "scale=1080:1920,"
        f"subtitles='{srt_path}':force_style='FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Alignment=2,MarginV=110'"
    )
    run_cmd([
        "ffmpeg", "-y",
        "-i", cut_video,
        "-vf", vf_filter,
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        out_video,
    ])

    status = f"हो गया! भाषा: {info.language} (confidence: {info.language_probability:.2f})"
    return out_video, status


with gr.Blocks(title="YouTube 9:16 Clipper") as demo:
    gr.Markdown("## YouTube 9:16 Vertical Clipper (Auto Language Captions)")
    url = gr.Textbox(label="YouTube Link", placeholder="https://www.youtube.com/watch?v=...")
    with gr.Row():
        start_sec = gr.Number(label="Start (seconds)", value=0)
        end_sec = gr.Number(label="End (seconds)", value=45)
    model_size = gr.Dropdown(
        label="Whisper Model (CPU)",
        choices=["tiny", "base", "small"],
        value="base",
    )
    btn = gr.Button("Generate 9:16 Clip", variant="primary")
    out_video = gr.Video(label="Output 9:16 Short")
    status = gr.Textbox(label="Status")

    btn.click(make_clip, inputs=[url, start_sec, end_sec, model_size], outputs=[out_video, status])

demo.launch()
