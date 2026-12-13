r"""
رونویسی دوره‌ی FeneFX روی ویندوز با GPU محلی (مثلاً RTX 4050 با 6GB)
هم‌ارز نوت‌بوک course_transcribe_colab.ipynb؛ روند اصلی همچنان Colab است.

نصب (یک‌بار، در PowerShell):
    winget install Gyan.FFmpeg
    winget install Git.Git
    py -m venv venv
    venv\Scripts\activate
    pip install faster-whisper imagehash pillow requests nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"

اجرا:
    python transcribe_local_windows.py          # حالت تست: ۱۰ دقیقه‌ی اول ویدئوی ۱
    python transcribe_local_windows.py --full   # کل فهرست

توکن گیت‌هاب: در GITHUB_TOKEN پایین بگذارید، یا متغیر محیطی GH_TOKEN، یا موقع اجرا وارد کنید.
"""
import sys, os, re, json, glob, time, shutil, subprocess, getpass
from pathlib import Path
import requests

# ===================== تنظیمات =====================
TEST_MODE = "--full" not in sys.argv

PUSH_TO_REPO = True
GITHUB_TOKEN = ""                      # اینجا بین دو گیومه (نسخه‌ی ریپو را با توکن پر نکنید)
REPO = "akhiAki/code-space"
BRANCH = "main"
REPO_SUBDIR = "google colab/course_output"
PUSH_FRAMES = True
MAX_FRAMES_PER_VIDEO = 250

WORK_DIR = Path.home() / "course_work"   # خروجی و بکاپ محلی (معادل Drive)
CLONE = Path.home() / "code-space-clone"

VIDEO_URLS = [
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/1.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/2.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/3.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/4.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/5.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/6.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/7.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/8.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/9.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/10.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/11.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/12.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/13.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/14.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/15.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/16.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/17.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/18.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/19.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/20.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/21.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/22.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/23.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/24.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/25.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/26.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/27.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/28.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/29.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/30.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/31.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/32.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/33.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/34.mp4",
]

MODEL_NAME = "large-v3"
COMPUTE_TYPE = "int8_float16"          # برای 6GB VRAM؛ اگر کارت قوی‌تر دارید "float16"
LANGUAGE = "fa"
TERMS = ("اسمارت مانی، ICT، نقدینگی، لیکوییدیتی، شکار استاپ، اردر بلاک، فیر ولیو گپ، شکست ساختار، تغییر کاراکتر، "
         "پرایس اکشن، حمایت و مقاومت، حد ضرر، حد سود، ریسک به ریوارد، مدیریت سرمایه، لات، پیپ، اسپرد، لوریج، مارجین، "
         "سشن لندن، سشن نیویورک، کیل زون، پریمیوم و دیسکانت، های و لو، بک تست، ژورنال، سیستم معاملاتی، تایم فریم، کندل")
EXTRACT_FRAMES = True
SCENE_THRESHOLD = 0.3
# ====================================================

def add_nvidia_dlls():
    """DLLهای cuBLAS/cuDNN نصب‌شده با pip را برای ویندوز قابل‌دیدن می‌کند."""
    import site, sysconfig
    bases = {sysconfig.get_paths()["purelib"], *site.getsitepackages()}
    for base in bases:
        for sub in Path(base, "nvidia").glob("*/bin"):
            os.environ["PATH"] = str(sub) + os.pathsep + os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(sub))

add_nvidia_dlls()
from faster_whisper import WhisperModel
import imagehash
from PIL import Image

for tool in ("ffmpeg", "git"):
    if not shutil.which(tool):
        sys.exit(f"{tool} پیدا نشد. اول آن را نصب کنید (بالای فایل را ببینید).")

TOKEN = None
REPO_OUT = None
TMP = WORK_DIR / "tmp"
for d in ("transcripts", "frames"):
    (WORK_DIR / d).mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

def git(*a):
    r = subprocess.run(["git", "-C", str(CLONE), *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).replace(TOKEN or "@@", "***")

if PUSH_TO_REPO:
    TOKEN = GITHUB_TOKEN.strip() or os.environ.get("GH_TOKEN") or getpass.getpass("GitHub token (ذخیره نمی‌شود): ")
    if not CLONE.exists():
        r = subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH,
                            f"https://x-access-token:{TOKEN}@github.com/{REPO}.git", str(CLONE)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("clone OK" if r.returncode == 0 else "clone ERROR: " + r.stderr.replace(TOKEN, "***"))
    git("config", "user.name", REPO.split("/")[0]); git("config", "user.email", "local@users.noreply.github.com")
    REPO_OUT = CLONE / REPO_SUBDIR
    (REPO_OUT / "transcripts").mkdir(parents=True, exist_ok=True); (REPO_OUT / "frames").mkdir(parents=True, exist_ok=True)

def push_to_repo(msg):
    if not PUSH_TO_REPO: return
    git("add", "-A")
    code, out = git("commit", "-m", msg)
    if code != 0 and "nothing to commit" in out: return
    for _ in range(3):
        git("pull", "--rebase", "origin", BRANCH)
        code, out = git("push", "origin", BRANCH)
        if code == 0: print("  ↑ به ریپو ارسال شد"); return
        time.sleep(5)
    print("  ✘ push ناموفق:", out[-300:])

def check(u):
    try:
        r = requests.get(u, headers={"Range": "bytes=0-0"}, stream=True, timeout=30)
        size = r.headers.get("Content-Range", "").split("/")[-1]
        r.close()
        return r.status_code, (int(size) / 1e6 if size.isdigit() else 0)
    except Exception as e:
        return str(e)[:40], 0

def download(url, dest):
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1024 * 1024): f.write(chunk)

def extract_audio(video, wav, limit=None):
    cmd = ["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000"] + (["-t", str(limit)] if limit else [])
    subprocess.run(cmd + [str(wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def fmt(t, srt=False):
    h, rem = divmod(int(t), 3600); m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{int((t % 1) * 1000):03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"

def transcribe(model, wav, name):
    segments, _ = model.transcribe(str(wav), language=LANGUAGE, initial_prompt=TERMS, vad_filter=True,
                                   beam_size=5, condition_on_previous_text=False, temperature=0.0)
    segs = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    outs = [WORK_DIR / "transcripts"] + ([REPO_OUT / "transcripts"] if REPO_OUT else [])
    for d in outs:
        b = d / name
        Path(f"{b}.txt").write_text("\n".join(s["text"] for s in segs), encoding="utf-8")
        Path(f"{b}.timed.txt").write_text("\n".join(f"[{fmt(s['start'])}] {s['text']}" for s in segs), encoding="utf-8")
        Path(f"{b}.srt").write_text("".join(
            f"{i}\n{fmt(s['start'], True)} --> {fmt(s['end'], True)}\n{s['text']}\n\n" for i, s in enumerate(segs, 1)), encoding="utf-8")
        Path(f"{b}.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
    return len(segs)

def extract_frames(video, name):
    fdir = TMP / f"{name}_frames"; shutil.rmtree(fdir, ignore_errors=True); fdir.mkdir(parents=True)
    p = subprocess.run(["ffmpeg", "-y", "-i", str(video), "-vf",
                        f"select='gt(scene,{SCENE_THRESHOLD})',showinfo,scale=960:-2", "-fps_mode", "vfr", "-q:v", "5",
                        str(fdir / "%05d.jpg")], capture_output=True, text=True, encoding="utf-8", errors="replace")
    times = [float(t) for t in re.findall(r"pts_time:([\d.]+)", p.stderr)]
    files = sorted(fdir.glob("*.jpg")); kept = []; last = None
    for f, t in zip(files, times):
        h = imagehash.phash(Image.open(f))
        if last is None or (h - last) > 5: kept.append((f, t)); last = h
    if len(kept) > MAX_FRAMES_PER_VIDEO:
        step = len(kept) / MAX_FRAMES_PER_VIDEO
        kept = [kept[int(i * step)] for i in range(MAX_FRAMES_PER_VIDEO)]
    outs = [WORK_DIR / "frames"] + ([REPO_OUT / "frames"] if (REPO_OUT and PUSH_FRAMES) else [])
    for f, t in kept:
        h, rem = divmod(int(t), 3600); m, s = divmod(rem, 60)
        for d in outs: shutil.copy(f, d / f"{name}_{h:02d}-{m:02d}-{s:02d}.jpg")
    shutil.rmtree(fdir, ignore_errors=True)
    return len(kept)

def write_progress():
    if not REPO_OUT: return
    done = sorted(f.stem for f in (REPO_OUT / "transcripts").glob("*.json") if "_TEST" not in f.stem)
    (REPO_OUT / "PROGRESS.md").write_text(
        f"# پیشرفت رونویسی\n\nانجام‌شده: {len(done)} ویدئو\n\n" + "\n".join(f"- {d}" for d in done) + "\n", encoding="utf-8")

def main():
    all_jobs = [(e[0], e[1]) if isinstance(e, (tuple, list)) else (f"{i:02d}", e) for i, e in enumerate(VIDEO_URLS, 1)]
    jobs = []
    for name, u in all_jobs:
        if not TEST_MODE and ((WORK_DIR / "transcripts" / f"{name}.json").exists() or
                              (REPO_OUT and (REPO_OUT / "transcripts" / f"{name}.json").exists())):
            continue
        st, mb = check(u)
        ok = st in (200, 206)
        print(name, st, f"{mb:.0f} MB" if ok else "← لینک مشکل دارد")
        if ok: jobs.append((name, u))
        if TEST_MODE and ok: break
    print(len(jobs), "ویدئو در صف", "(حالت تست)" if TEST_MODE else "")
    if not jobs: return

    model = WhisperModel(MODEL_NAME, device="cuda", compute_type=COMPUTE_TYPE)
    for name, src in jobs:
        tag = name + ("_TEST" if TEST_MODE else "")
        t0 = time.time(); video = TMP / f"{name}.mp4"; wav = TMP / f"{name}.wav"
        try:
            print("دانلود", name); download(src, video)
            extract_audio(video, wav, limit=600 if TEST_MODE else None)
            n = transcribe(model, wav, tag)
            nf = extract_frames(video, name) if (EXTRACT_FRAMES and not TEST_MODE) else 0
            write_progress()
            print(f"✔ {name}: {n} بخش متن، {nf} فریم، {(time.time() - t0) / 60:.1f} دقیقه")
            push_to_repo(f"Add transcript {tag}")
        except Exception as e:
            print("✘ خطا در", name, e)
        finally:
            for f in (wav, video):
                if f.exists(): f.unlink()
    print("پایان.")

if __name__ == "__main__":
    main()
