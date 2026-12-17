r"""
رونویسی دوره‌ی FeneFX روی ویندوز با GPU محلی (مثلاً RTX 4050 با 6GB)
هم‌ارز نوت‌بوک course_transcribe_colab.ipynb؛ روند اصلی همچنان Colab است.

نصب (یک‌بار، در PowerShell):
    winget install Gyan.FFmpeg
    winget install Git.Git
    py -m venv venv
    venv\Scripts\activate
    pip install faster-whisper imagehash pillow requests numpy curl_cffi nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"

اجرا:
    python transcribe_local_windows.py          # حالت تست: ۱۰ دقیقه‌ی اول اولین ویدئوی سالم
    python transcribe_local_windows.py --full   # کل فهرست

توکن گیت‌هاب برای هر ریپو: متغیر محیطی (GH_TOKEN برای ریپوی اول، GH_TOKEN2 برای دوم) یا موقع اجرا وارد کنید
(Enter = رد کردن آن ریپو). خروجی‌ها هم‌زمان در همه‌ی ریپوهای فهرست REPOS commit می‌شوند.
(نسخه‌ی ریپو را هرگز با توکن پر نکنید.)
"""
import sys, os, re, json, glob, time, shutil, subprocess, getpass
from pathlib import Path
import requests
import numpy as np

# ===================== تنظیمات =====================
TEST_MODE = "--full" not in sys.argv
TEST_MINUTES = 10             # حالت تست: چند دقیقه‌ی اول (None = کل ویدئو)

PUSH_TO_REPO = True
REPOS = [   # secret = نام متغیر محیطی توکن؛ token را در نسخه‌ی ریپو خالی بگذارید
    {"repo": "akhiAki/code-space",           "secret": "GH_TOKEN",  "token": ""},
    {"repo": "shopAppDeveloper/code-space2", "secret": "GH_TOKEN2", "token": ""},
]
BRANCH = "main"
REPO_SUBDIR = "google colab/course_output"
PUSH_FRAMES = True
MAX_FRAMES_PER_VIDEO = 250

WORK_DIR = Path.home() / "course_work"   # خروجی محلی
CLONE_ROOT = Path.home() / "code-space-clones"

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
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/11.MP4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/12.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/13.MP4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/14.mp4",
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/15.MP4",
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
    "https://s3.ahangariholding.com/fenefx/learnforex/0-1000/32.MP4",
]

# اگر لینکی ۴۰۴ داد (به .mp4 و .MP4 دقت کنید)، آدرس درست را اینجا بنویسید: {"11": "https://..."}
URL_OVERRIDES = {}

MODEL_NAME = "large-v3"
COMPUTE_TYPE = "int8_float16"          # برای 6GB VRAM؛ اگر کارت قوی‌تر دارید "float16"
LANGUAGE = "fa"
TERMS = ("دوره‌ی صفر تا هزار فنفیکس با تدریس محمد آهنگری، بنیان‌گذار آکادمی خلاق. بازارهای مالی: فارکس، ارز دیجیتال، سهام. "
         "سوددهی، ارزش افزوده، استراتژی معاملاتی، سیستم معاملاتی، مارکت میکر، بانک‌های مرکزی، نقدینگی، پرایس اکشن، "
         "اسمارت مانی، ICT، RTM، MACD، ال بروکس، ماینر، سم سایدن، اردر بلاک، فیر ولیو گپ، حد ضرر، حد سود، ریسک به ریوارد")
EXTRACT_FRAMES = True
SCENE_THRESHOLD = 0.3
# ====================================================

# ----- فهرست اصلاح خطاهای تکراری Whisper (فقط خروجی .clean می‌سازد؛ متن خام دست‌نخورده می‌ماند) -----
W = r"؀-ۿ‌"           # حروف فارسی؛ برای جلوگیری از جایگزینی وسط کلمه
def _w(word): return rf"(?<![{W}]){word}(?![{W}])"

GLOSSARY = [   # (الگوی regex, جایگزین) به‌ترتیب اعمال می‌شود. فقط خطاهای مطمئن اینجا بیایند.
    (r"سفر تا هزار", "صفر تا هزار"),
    (r"عرض دی[ژج]یتال", "ارز دیجیتال"),
    (r"دیژیتال", "دیجیتال"),
    (r"اف[سص]وده", "افزوده"),
    (r"(?:عرضش|عرش) افزوده", "ارزش افزوده"),
    (r"ازافه", "اضافه"),
    (r"استراتیجی|ستریتژی|استراتژه", "استراتژی"),
    (rf"استراتیج(?![{W}])", "استراتژی"),
    (r"سودهی", "سوددهی"),
    (r"سروت", "ثروت"),
    (r"زرر", "ضرر"),
    (r"ملیارد", "میلیارد"),
    (r"ملیون", "میلیون"),
    (r"وازار", "بازار"),
    (r"استافت ریدر", "استاپ تریدر"),
    (r"استاب", "استاپ"),
    (_w("ستاف"), "ستاپ"),
    (_w("تلا"), "طلا"),
    (r"سم سایده", "سم سایدن"),
    (r"مارکت ویکری", "مارکت میکری"),
    (r"عمل و اکسل عمل[هل]?", "عمل و عکس‌العمل"),
    (r"آر تی ام|" + _w("ارتیم"), "RTM"),
    (r"آی سی تی", "ICT"),
    (rf"(?<!ا)سمارت ?مانی|اسمارتمانی", "اسمارت مانی"),
    (r"دارنهاردی", "دارن هاردی"),
    (r"بنیانگزار", "بنیان‌گذار"),
    (r"اکادمی", "آکادمی"),
    (r"اراهه", "ارائه"),
    (r"تأمین سرمایی", "تأمین سرمایه"),
    (r"روک و رو راست", "رک و راست"),
    (r"خط خدود", "خط و خطوط"),
    (r"دوت اتفاق", "دو تا اتفاق"),
    (r"سنترل بانک", "سنترال بانک"),
    (r"تدبین", "تدوین"),
    (_w("نکتر"), "نکته"),
    (r"لایم فکت ریدر یا", "لاینفک تریدری هست"),
]

def clean_text(t):
    n = 0
    for pat, rep in GLOSSARY:
        t, k = re.subn(pat, rep, t); n += k
    return t, n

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

TMP = WORK_DIR / "tmp"
for d in ("transcripts", "frames"):
    (WORK_DIR / d).mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

# ---------- ریپوها ----------
RP = []       # {"repo","token","clone","out"}

def _git(clone, token, *a):
    r = subprocess.run(["git", "-C", str(clone), *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).replace(token or "@@", "***")

def _token(cfg):
    tok = (cfg.get("token") or "").strip() or (os.environ.get(cfg.get("secret", "")) or "").strip()
    return tok or getpass.getpass(f"توکن گیت‌هاب برای {cfg['repo']} (Enter = رد کردن این ریپو): ").strip()

def push_to_repo(msg):
    if not PUSH_TO_REPO: return
    for r in RP:
        g = lambda *a: _git(r["clone"], r["token"], *a)
        g("add", "-A")
        code, out = g("commit", "-m", msg)
        if code != 0 and "nothing to commit" in out: continue
        ok = False
        for _ in range(3):
            g("pull", "--rebase", "origin", BRANCH)
            code, out = g("push", "origin", BRANCH)
            if code == 0: ok = True; break
            time.sleep(5)
        print(f"  ↑ ارسال شد: {r['repo']}" if ok else f"  ✘ push ناموفق ({r['repo']}): {out[-300:]}")

def sync_repos():
    """فایل‌هایی که فقط در یک ریپو هستند را در بقیه هم می‌گذارد."""
    if len(RP) < 2: return
    changed = False
    for sub in ("transcripts", "frames"):
        if sub == "frames" and not PUSH_FRAMES: continue
        union = {}
        for r in RP:
            d = Path(r["out"]) / sub
            for f in (d.iterdir() if d.is_dir() else []): union.setdefault(f.name, f)
        for r in RP:
            d = Path(r["out"]) / sub; d.mkdir(parents=True, exist_ok=True)
            for name, srcf in union.items():
                if not (d / name).exists(): shutil.copy(srcf, d / name); changed = True
    if changed: print("همگام‌سازی فایل‌ها بین ریپوها..."); push_to_repo("Sync outputs between repos")

if PUSH_TO_REPO:
    CLONE_ROOT.mkdir(parents=True, exist_ok=True)
    for cfg in REPOS:
        repo = cfg["repo"]; tok = _token(cfg)
        if not tok: print("⚠ بدون توکن، رد شد:", repo); continue
        clone = CLONE_ROOT / repo.replace("/", "__")
        if not clone.exists():
            r = subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH,
                                f"https://x-access-token:{tok}@github.com/{repo}.git", str(clone)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0:
                print("clone ERROR:", repo, r.stderr.replace(tok, "***")[-300:]); continue
            print("clone OK:", repo)
        _git(clone, tok, "config", "user.name", repo.split("/")[0]); _git(clone, tok, "config", "user.email", "local@users.noreply.github.com")
        out = clone / REPO_SUBDIR
        (out / "transcripts").mkdir(parents=True, exist_ok=True); (out / "frames").mkdir(parents=True, exist_ok=True)
        RP.append({"repo": repo, "token": tok, "clone": clone, "out": out})
    print("ریپوهای فعال:", ", ".join(r["repo"] for r in RP) or "هیچ‌کدام")
REPO_OUTS = [r["out"] for r in RP]
sync_repos()

# ---------- دانلود شبیه مرورگر ----------
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

def browser_headers(u, rng="bytes=0-"):
    return {"accept": "*/*", "accept-encoding": "identity", "accept-language": "en-US,en;q=0.9",
            "cache-control": "no-cache", "pragma": "no-cache", "range": rng, "referer": u,
            "sec-fetch-dest": "video", "sec-fetch-mode": "cors", "sec-fetch-site": "same-origin", "user-agent": UA}

def http_get(u, rng="bytes=0-"):
    """اول requests با هدرهای مرورگر؛ اگر رد شد، curl_cffi (اتصال شبیه کروم)."""
    H = browser_headers(u, rng)
    try:
        r = requests.get(u, headers=H, stream=True, timeout=(30, 120))
        if r.status_code in (200, 206, 404): return r
        r.close()
    except Exception:
        pass
    from curl_cffi import requests as cr
    return cr.get(u, headers=H, impersonate="chrome", stream=True, timeout=120)

def check(u):
    try:
        r = http_get(u, "bytes=0-0")
        st = r.status_code
        cr_ = r.headers.get("content-range", "")
        size = cr_.split("/")[-1] if "/" in cr_ else r.headers.get("content-length", "")
        ctype = r.headers.get("content-type", "").lower()
        r.close()
        if st in (200, 206) and "text/html" in ctype: return "HTML", 0
        return st, (int(size) / 1e6 if str(size).isdigit() else 0)
    except Exception as e:
        return str(e)[:60], 0

def download(url, dest, tries=3):
    last = None
    for k in range(tries):
        try:
            r = http_get(url, "bytes=0-")
            if r.status_code not in (200, 206): raise Exception(f"HTTP {r.status_code}")
            if "text/html" in r.headers.get("content-type", "").lower():
                raise Exception("سرور به‌جای ویدئو صفحه‌ی HTML برگرداند")
            expected = int(r.headers.get("content-length", 0) or 0)
            got = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk: f.write(chunk); got += len(chunk)
            r.close()
            if got == 0: raise Exception("فایل دانلودشده خالی است")
            if expected and got < expected: raise Exception(f"دانلود ناقص ({got}/{expected} بایت)")
            print(f"  دانلود شد: {got / 1e6:.0f} MB"); return
        except Exception as e:
            last = e; print(f"  تلاش {k + 1}/{tries} ناموفق: {e}"); time.sleep(5)
    raise last

# ---------- صدا، رونویسی، فریم ----------
def extract_audio(video, wav, limit=None):
    cmd = ["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000"] + (["-t", str(limit)] if limit else [])
    subprocess.run(cmd + [str(wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def load_audio(path):
    """خواندن صدا با ffmpeg بدون PyAV (دور زدن خطای metadata_errors)."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)

def fmt(t, srt=False):
    h, rem = divmod(int(t), 3600); m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{int((t % 1) * 1000):03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"

def transcribe(model, wav, name):
    segments, _ = model.transcribe(load_audio(wav), language=LANGUAGE, initial_prompt=TERMS, vad_filter=True,
                                   beam_size=5, condition_on_previous_text=False, temperature=0.0)
    segs = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    raw = "\n".join(s["text"] for s in segs)
    timed = "\n".join(f"[{fmt(s['start'])}] {s['text']}" for s in segs)
    ct, k = clean_text(raw); cts, _ = clean_text(timed)
    for d in [WORK_DIR / "transcripts"] + [Path(r) / "transcripts" for r in REPO_OUTS]:
        b = d / name
        Path(f"{b}.txt").write_text(raw, encoding="utf-8")
        Path(f"{b}.timed.txt").write_text(timed, encoding="utf-8")
        Path(f"{b}.srt").write_text("".join(
            f"{i}\n{fmt(s['start'], True)} --> {fmt(s['end'], True)}\n{s['text']}\n\n" for i, s in enumerate(segs, 1)), encoding="utf-8")
        Path(f"{b}.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
        Path(f"{b}.clean.txt").write_text(ct, encoding="utf-8")
        Path(f"{b}.clean.timed.txt").write_text(cts, encoding="utf-8")
    print(f"  اصلاح خودکار: {k} جایگزینی")
    return len(segs)

def run_ffmpeg_frames(video, fdir, limit=None):
    """-fps_mode در ffmpeg جدید، -vsync در ffmpeg قدیمی."""
    for flag in (["-fps_mode", "vfr"], ["-vsync", "vfr"]):
        p = subprocess.run(["ffmpeg", "-y"] + (["-t", str(limit)] if limit else []) + ["-i", str(video), "-vf",
                            f"select='gt(scene,{SCENE_THRESHOLD})',showinfo,scale=960:-2", *flag, "-q:v", "5",
                            str(fdir / "%05d.jpg")], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode == 0: return p
    raise RuntimeError("استخراج فریم ناموفق: " + p.stderr[-300:])

def extract_frames(video, name, limit=None):
    fdir = TMP / f"{name}_frames"; shutil.rmtree(fdir, ignore_errors=True); fdir.mkdir(parents=True)
    p = run_ffmpeg_frames(video, fdir, limit)
    times = [float(t) for t in re.findall(r"pts_time:([\d.]+)", p.stderr)]
    files = sorted(fdir.glob("*.jpg")); kept = []; last = None
    for f, t in zip(files, times):
        h = imagehash.phash(Image.open(f))
        if last is None or (h - last) > 5: kept.append((f, t)); last = h
    if len(kept) > MAX_FRAMES_PER_VIDEO:
        step = len(kept) / MAX_FRAMES_PER_VIDEO
        kept = [kept[int(i * step)] for i in range(MAX_FRAMES_PER_VIDEO)]
    outs = [WORK_DIR / "frames"] + ([Path(r) / "frames" for r in REPO_OUTS] if PUSH_FRAMES else [])
    for f, t in kept:
        h, rem = divmod(int(t), 3600); m, s = divmod(rem, 60)
        for d in outs: shutil.copy(f, d / f"{name}_{h:02d}-{m:02d}-{s:02d}.jpg")
    shutil.rmtree(fdir, ignore_errors=True)
    return len(kept)

def write_progress():
    for r in REPO_OUTS:
        done = sorted(f.stem for f in (Path(r) / "transcripts").glob("*.json") if "_TEST" not in f.stem and ".clean" not in f.stem)
        (Path(r) / "PROGRESS.md").write_text(
            f"# پیشرفت رونویسی\n\nانجام‌شده: {len(done)} ویدئو\n\n" + "\n".join(f"- {d}" for d in done) + "\n", encoding="utf-8")

def main():
    all_jobs = []
    for i, e in enumerate(VIDEO_URLS, 1):
        name, u = (e[0], e[1]) if isinstance(e, (tuple, list)) else (f"{i:02d}", e)
        all_jobs.append((name, URL_OVERRIDES.get(name) or URL_OVERRIDES.get(str(i)) or u))
    jobs, bad = [], []
    for name, u in all_jobs:
        if not TEST_MODE and ((WORK_DIR / "transcripts" / f"{name}.json").exists() or
                              any((Path(r) / "transcripts" / f"{name}.json").exists() for r in REPO_OUTS)):
            continue
        st, mb = check(u)
        ok = st in (200, 206)
        print(name, st, f"{mb:.0f} MB" if ok else "← لینک مشکل دارد")
        (jobs if ok else bad).append((name, u) if ok else name)
        if TEST_MODE and ok: break
        time.sleep(0.5)
    print(len(jobs), "ویدئو در صف", "(حالت تست)" if TEST_MODE else "")
    if bad: print("لینک‌های خراب:", ", ".join(bad), "← آدرس درست را در URL_OVERRIDES بنویسید.")
    if not jobs: return

    model = WhisperModel(MODEL_NAME, device="cuda", compute_type=COMPUTE_TYPE)
    failed = []
    for name, src in jobs:
        tag = name + ("_TEST" if TEST_MODE else "")
        t0 = time.time(); video = TMP / f"{name}.mp4"; wav = TMP / f"{name}.wav"
        try:
            print("دانلود", name); download(src, video)
            lim = (TEST_MINUTES * 60 if TEST_MINUTES else None) if TEST_MODE else None
            extract_audio(video, wav, limit=lim)
            n = transcribe(model, wav, tag)
            nf = 0
            if EXTRACT_FRAMES:
                try: nf = extract_frames(video, tag, limit=lim)
                except Exception as fe: print("  ⚠ استخراج فریم ناموفق (رونویسی ذخیره شد و ادامه می‌دهیم):", repr(fe)[:200])
            write_progress()
            print(f"✔ {name}: {n} بخش متن، {nf} فریم، {(time.time() - t0) / 60:.1f} دقیقه")
            push_to_repo(f"Add transcript {tag}")
        except Exception as e:
            failed.append(name); print("✘ خطا در", name, "→", repr(e))
        finally:
            for f in (wav, video):
                if f.exists(): f.unlink()
        time.sleep(2)
    print("پایان." + (f"  ناموفق: {', '.join(failed)}" if failed else ""))

if __name__ == "__main__":
    main()
