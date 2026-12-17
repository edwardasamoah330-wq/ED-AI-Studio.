# fix
import asyncio
import base64
import json
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import List, Optional

import edge_tts
import httpx
import imageio_ffmpeg
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEMO_MODE = os.getenv("DEMO_MODE", "true").strip().lower() == "true"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
FAL_KEY = os.getenv("FAL_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
FAL_I2V_MODEL = os.getenv("FAL_I2V_MODEL", "fal-ai/kling-video/v1.6/standard/image-to-video")
FAL_T2V_MODEL = os.getenv("FAL_T2V_MODEL", "fal-ai/kling-video/v1.6/standard/text-to-video")

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="ED AI Studio Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


class StoryboardRequest(BaseModel):
    story: str
    style: str = "cinematic"


class RenderSceneRequest(BaseModel):
    title: str
    prompt: str
    dialogue: str = ""
    shot: str = "Wide Establishing"
    duration: int = 5
    style: str = "cinematic"
    voice: str = "nova"
    generate_audio: bool = True


class ExportClip(BaseModel):
    title: str
    video_url: str
    audio_url: Optional[str] = None
    duration: float = 5.0


class ExportRequest(BaseModel):
    clips: List[ExportClip]


EDGE_VOICE_MAP = {
    "nova": "en-US-JennyNeural",
    "alloy": "en-US-AriaNeural",
    "echo": "en-US-GuyNeural",
    "fable": "en-GB-SoniaNeural",
    "onyx": "en-US-ChristopherNeural",
    "shimmer": "en-US-MichelleNeural",
}
@app.get("/")
def root():
    return FileResponse(BASE_DIR.parent / "frontend" / "index.html")


async def generate_free_edge_tts(text: str, voice: str = "nova") -> Optional[str]:
    if not text or not text.strip():
        return None
    edge_voice = EDGE_VOICE_MAP.get(voice, "en-US-JennyNeural")
    filename = f"voice_{uuid.uuid4().hex[:10]}.mp3"
    filepath = OUTPUT_DIR / filename
    try:
        communicate = edge_tts.Communicate(text.strip(), edge_voice)
        await communicate.save(str(filepath))
        return f"/outputs/{filename}"
    except Exception:
        return None


async def generate_openai_tts(text: str, voice: str = "nova") -> Optional[str]:
    if not text or not text.strip():
        return None
    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("your_"):
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is missing.")

    valid_voices = {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}
    chosen_voice = voice if voice in valid_voices else "nova"

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={"model": "tts-1", "input": text.strip(), "voice": chosen_voice},
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"OpenAI TTS error: {resp.text}")

    filename = f"voice_{uuid.uuid4().hex[:10]}.mp3"
    (OUTPUT_DIR / filename).write_bytes(resp.content)
    return f"/outputs/{filename}"


async def generate_tts(text: str, voice: str = "nova") -> Optional[str]:
    if DEMO_MODE:
        return await generate_free_edge_tts(text, voice)
    return await generate_openai_tts(text, voice)


def demo_photo_to_mp4(image_bytes: bytes, camera_motion: str, duration: int) -> str:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    uid = uuid.uuid4().hex[:10]
    temp_img = OUTPUT_DIR / f"tmp_{uid}.jpg"
    out_mp4 = OUTPUT_DIR / f"vid_{uid}.mp4"
    temp_img.write_bytes(image_bytes)

    dur = 10 if int(duration) >= 8 else 5
    frames = dur * 24

    base_scale = (
        "scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )

    if camera_motion == "pan":
        vf = (
            f"{base_scale},"
            f"zoompan=z='1.15':x='(iw-iw/zoom)*on/{frames}':y='ih/2-(ih/zoom/2)'"
            f":d={frames}:s=1280x720:fps=24,format=yuv420p"
        )
    elif camera_motion in ("orbit", "handheld"):
        vf = (
            f"{base_scale},"
            f"zoompan=z='1.12+0.03*sin(on/18)':x='iw/2-(iw/zoom/2)+18*sin(on/14)':y='ih/2-(ih/zoom/2)+8*cos(on/16)'"
            f":d={frames}:s=1280x720:fps=24,format=yuv420p"
        )
    elif camera_motion == "static":
        vf = f"{base_scale},zoompan=z='1.0':d={frames}:s=1280x720:fps=24,format=yuv420p"
    else:
        vf = (
            f"{base_scale},"
            f"zoompan=z='min(zoom+0.0018,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={frames}:s=1280x720:fps=24,format=yuv420p"
        )

    cmd = [
        ffmpeg_exe, "-y",
        "-i", str(temp_img),
        "-vf", vf,
        "-t", str(dur),
        "-c:v", "libx264", "-preset", "ultrafast",
        str(out_mp4),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"FFmpeg demo photo error: {proc.stderr[-300:]}")
    finally:
        temp_img.unlink(missing_ok=True)

    return f"/outputs/{out_mp4.name}"


def demo_scene_to_mp4(title: str, style: str, duration: int) -> str:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    uid = uuid.uuid4().hex[:10]
    out_mp4 = OUTPUT_DIR / f"vid_{uid}.mp4"
    dur = 10 if int(duration) >= 8 else 5

    palette = {
        "cinematic": ["0x141b33", "0x231942", "0x0f293a", "0x2c1628"],
        "noir": ["0x0a0f1f", "0x1b0b2e", "0x082032", "0x14141f"],
        "documentary": ["0x1d2d28", "0x263238", "0x1f2a38", "0x2b2923"],
        "golden": ["0x3b1f1a", "0x422817", "0x2e1b30", "0x382a19"],
    }
    colors = palette.get(style, palette["cinematic"])
    idx = sum(ord(c) for c in title) % len(colors)
    bg_color = colors[idx]

    cmd = [
        ffmpeg_exe, "-y",
        "-f", "lavfi",
        "-i", f"color=c={bg_color}:s=1280x720:r=24:d={dur}",
        "-vf", "fade=t=in:st=0:d=0.6,format=yuv420p",
        "-c:v", "libx264", "-preset", "ultrafast",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=f"FFmpeg demo scene error: {proc.stderr[-300:]}")
    return f"/outputs/{out_mp4.name}"


async def run_fal_video_job(model_id: str, payload: dict) -> str:
    if not FAL_KEY or FAL_KEY.startswith("your_"):
        raise HTTPException(status_code=400, detail="FAL_KEY is missing.")

    headers = {"Authorization": f"Key {FAL_KEY}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=120.0) as client:
        submit = await client.post(f"https://queue.fal.run/{model_id}", headers=headers, json=payload)
        if submit.status_code not in (200, 201, 202):
            raise HTTPException(status_code=502, detail=f"fal.ai submit error: {submit.text}")

        job = submit.json()
        status_url = job.get("status_url")
        response_url = job.get("response_url")
        if not status_url or not response_url:
            raise HTTPException(status_code=502, detail=f"Unexpected fal.ai response: {job}")

        for _ in range(120):
            await asyncio.sleep(2.0)
            st_data = (await client.get(status_url, headers=headers)).json()
            status = st_data.get("status")
            if status == "COMPLETED":
                break
            if status in ("FAILED", "CANCELLED"):
                raise HTTPException(status_code=502, detail=f"fal.ai job failed: {st_data}")
        else:
            raise HTTPException(status_code=504, detail="Video generation timed out.")

        res_data = (await client.get(response_url, headers=headers)).json()
        video_url = (res_data.get("video") or {}).get("url")
        if not video_url:
            raise HTTPException(status_code=502, detail=f"No video URL returned: {res_data}")

        vid_bytes = await client.get(video_url)
        filename = f"vid_{uuid.uuid4().hex[:10]}.mp4"
        (OUTPUT_DIR / filename).write_bytes(vid_bytes.content)
        return f"/outputs/{filename}"


@app.get("/")
async def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
async def health():
    return {"status": "ok", "demo_mode": DEMO_MODE}


@app.post("/api/storyboard")
async def create_storyboard(req: StoryboardRequest):
    if not req.story.strip():
        raise HTTPException(status_code=400, detail="Story cannot be empty.")

    if DEMO_MODE:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", req.story.strip()) if s.strip()]
        if not sentences:
            sentences = [req.story.strip()]

        shots = ["Wide Establishing", "Medium Tracking", "Over-the-Shoulder", "Dramatic Close-Up"]
        voices = ["nova", "echo"]
        scenes = []
        for i, line in enumerate(sentences[:5]):
            quote = re.search(r'"([^"]+)"', line)
            dialogue = quote.group(1) if quote else line
            scenes.append({
                "title": f"Scene {i + 1}",
                "prompt": line,
                "dialogue": dialogue,
                "speaker": "Maya" if i % 2 == 0 else "Courier",
                "voice": voices[i % 2],
                "shot": shots[i % len(shots)],
                "duration": 5,
            })
        return {
            "characters": [
                {"name": "Maya", "voice": "nova", "color": "#00d4ff"},
                {"name": "Courier", "voice": "echo", "color": "#f59e0b"},
            ],
            "scenes": scenes,
        }

    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("your_"):
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is missing.")

    system_prompt = (
        "You are an expert film director for ED AI Studio. "
        "Break the user's story into 3 to 5 sequential live-action movie scenes. "
        "Return strict JSON:\n"
        '{"characters":[{"name":"string","voice":"alloy|echo|fable|onyx|nova|shimmer","color":"#00d4ff"}],'
        '"scenes":[{"title":"Scene 1","prompt":"Detailed visual + action prompt","dialogue":"Spoken line or empty",'
        '"speaker":"Character","voice":"nova","shot":"Wide Establishing|Medium Tracking|Over-the-Shoulder|Dramatic Close-Up","duration":5}]}'
    )

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": OPENAI_MODEL,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Visual Style: {req.style}\n\nStory:\n{req.story}"},
                ],
                "temperature": 0.7,
            },
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"OpenAI error: {resp.text}")

    return json.loads(resp.json()["choices"][0]["message"]["content"])


@app.post("/api/photo-to-video")
async def photo_to_video(
    photo: UploadFile = File(...),
    command: str = Form(...),
    camera_motion: str = Form("push"),
    duration: int = Form(5),
    dialogue: str = Form(""),
    voice: str = Form("nova"),
):
    raw_bytes = await photo.read()
    fal_dur = 10 if int(duration) >= 8 else 5

    if DEMO_MODE:
        video_url = await asyncio.to_thread(demo_photo_to_mp4, raw_bytes, camera_motion, fal_dur)
        audio_url = await generate_tts(dialogue, voice) if dialogue.strip() else None
        return {"video_url": video_url, "audio_url": audio_url, "duration": fal_dur, "prompt": command}

    mime = photo.content_type or "image/jpeg"
    data_uri = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('utf-8')}"
    full_prompt = f"{command.strip()}. Realistic human motion, {camera_motion} camera movement, 4k photorealistic."

    tasks = [
        run_fal_video_job(
            FAL_I2V_MODEL,
            {"prompt": full_prompt, "image_url": data_uri, "duration": str(fal_dur)},
        )
    ]
    if dialogue.strip():
        tasks.append(generate_tts(dialogue, voice))

    results = await asyncio.gather(*tasks)
    return {
        "video_url": results[0],
        "audio_url": results[1] if len(results) > 1 else None,
        "duration": fal_dur,
        "prompt": full_prompt,
    }


@app.post("/api/render-scene")
async def render_story_scene(req: RenderSceneRequest):
    fal_dur = 10 if int(req.duration) >= 8 else 5

    if DEMO_MODE:
        video_url = await asyncio.to_thread(demo_scene_to_mp4, req.title, req.style, fal_dur)
        audio_url = await generate_tts(req.dialogue, req.voice) if (req.generate_audio and req.dialogue.strip()) else None
        return {
            "title": req.title,
            "video_url": video_url,
            "audio_url": audio_url,
            "duration": fal_dur,
            "dialogue": req.dialogue,
            "shot": req.shot,
        }

    full_prompt = f"{req.shot} shot. {req.prompt}. {req.style} cinema style, photorealistic."
    tasks = [
        run_fal_video_job(
            FAL_T2V_MODEL,
            {"prompt": full_prompt, "duration": str(fal_dur), "aspect_ratio": "16:9"},
        )
    ]
    if req.generate_audio and req.dialogue.strip():
        tasks.append(generate_tts(req.dialogue, req.voice))

    results = await asyncio.gather(*tasks)
    return {
        "title": req.title,
        "video_url": results[0],
        "audio_url": results[1] if len(results) > 1 else None,
        "duration": fal_dur,
        "dialogue": req.dialogue,
        "shot": req.shot,
    }


@app.post("/api/export")
async def export_movie(req: ExportRequest):
    if not req.clips:
        raise HTTPException(status_code=400, detail="Timeline has no clips to export.")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    job_id = uuid.uuid4().hex[:8]
    normalized_files: List[Path] = []

    try:
        for idx, clip in enumerate(req.clips):
            vid_path = OUTPUT_DIR / Path(clip.video_url).name
            if not vid_path.exists():
                raise HTTPException(status_code=404, detail=f"Video file missing: {vid_path.name}")

            norm_path = OUTPUT_DIR / f"norm_{job_id}_{idx}.mp4"
            audio_path = (OUTPUT_DIR / Path(clip.audio_url).name) if clip.audio_url else None
            if audio_path and not audio_path.exists():
                audio_path = None

            if audio_path:
                cmd = [
                    ffmpeg_exe, "-y",
                    "-i", str(vid_path),
                    "-i", str(audio_path),
                    "-filter_complex",
                    "[0:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                    "pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=24,format=yuv420p[v];"
                    "[1:a]aresample=44100,aformat=channel_layouts=stereo,apad[a]",
                    "-map", "[v]", "-map", "[a]",
                    "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    str(norm_path),
                ]
            else:
                cmd = [
                    ffmpeg_exe, "-y",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-i", str(vid_path),
                    "-filter_complex",
                    "[1:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                    "pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=24,format=yuv420p[v]",
                    "-map", "[v]", "-map", "0:a",
                    "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    str(norm_path),
                ]

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise HTTPException(status_code=500, detail=f"FFmpeg normalize error: {proc.stderr[-300:]}")
            normalized_files.append(norm_path)

        concat_txt = OUTPUT_DIR / f"concat_{job_id}.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in normalized_files), encoding="utf-8")

        final_name = f"ed_ai_studio_movie_{job_id}.mp4"
        final_path = OUTPUT_DIR / final_name
        proc2 = subprocess.run(
            [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(final_path)],
            capture_output=True,
            text=True,
        )
        if proc2.returncode != 0:
            raise HTTPException(status_code=500, detail=f"FFmpeg concat error: {proc2.stderr[-300:]}")

        return {"export_url": f"/outputs/{final_name}", "filename": final_name}
    finally:
        for p in normalized_files:
            p.unlink(missing_ok=True)
        (OUTPUT_DIR / f"concat_{job_id}.txt").unlink(missing_ok=True)
```
