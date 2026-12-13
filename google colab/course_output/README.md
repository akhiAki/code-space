# course_output

محل ذخیره‌ی خروجی‌های رونویسی دوره‌ی FeneFX (نوت‌بوک `../course_transcribe_colab.ipynb`).

ساختار پیشنهادی:

```
course_output/
├── transcripts/   ← 01.txt، 01.timed.txt، 01.srt، 01.json، ...
└── frames/        ← فریم‌های چارت و اسلاید، مثل 01_00-31-20.jpg
```

## افزودن خروجی‌ها از Colab به این پوشه

بعد از اجرای نوت‌بوک، این سلول را اجرا کنید. توکن گیت‌هاب را در Colab از بخش **Secrets** (آیکن کلید) با نام `GH_TOKEN` ذخیره کنید و آن را داخل نوت‌بوک ننویسید.

```python
from google.colab import userdata
tok = userdata.get("GH_TOKEN")
!git clone https://{tok}@github.com/akhiAki/code-space.git /content/code-space
!mkdir -p "/content/code-space/google colab/course_output/transcripts"
!cp {OUT_DIR}/transcripts/*.txt {OUT_DIR}/transcripts/*.srt {OUT_DIR}/transcripts/*.json "/content/code-space/google colab/course_output/transcripts/"
%cd /content/code-space
!git add . && git -c user.name=akhiAki -c user.email=you@example.com commit -m "Add course transcripts" && git push
```

یا فایل‌ها را از Drive دانلود کنید و در چت برای Claude بفرستید تا او در این پوشه قرار دهد.
