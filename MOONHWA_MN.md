# Moonhwa MangaTranslator — Монгол веб хувилбар

Энэ хувилбар нь `meangrinch/MangaTranslator`-ийн жинхэнэ pipeline-ийг ашиглана.

- English → Mongolian default орчуулга
- Speech bubble болон зураг дээрх бичвэр илрүүлэх
- OpenCV inpainting-аар эх текстийг арилгах
- Noto Sans Cyrillic фонтоор Монгол текст бичих
- Нэг зураг болон ZIP/CBZ batch боловсруулах
- Google Gemini API provider

## Серверийн нууц тохиргоо

Private Hugging Face Space-ийн `Settings → Variables and secrets` хэсэгт:

- `GEMINI_API_KEY` — Google AI Studio-ийн key
- `HF_TOKEN` — outside-bubble detector model татах read token

Нууц түлхүүрүүдийг Git repository-д огт хадгалж болохгүй.

## CPU тохиргоо

Docker image нь CPU PyTorch ашиглана. Outside-bubble inpainting default нь `opencv`
тул diffusion болон local Japanese OCR model суулгахгүй. OCR + орчуулгыг Gemini хийж,
жинхэнэ MangaTranslator нь detection, цэвэрлэгээ, inpainting, typesetting-ийг хийнэ.
Энэ нь үнэгүй CPU hosting-д тохирсон боловч GPU-ээс удаан.

## Ажиллуулах

```bash
docker build -t moonhwa-manga-translator .
docker run --rm -p 7860:7860 \
  -e GEMINI_API_KEY=your_key \
  -e HF_TOKEN=your_hf_read_token \
  moonhwa-manga-translator
```

Дараа нь `http://127.0.0.1:7860` нээнэ.
