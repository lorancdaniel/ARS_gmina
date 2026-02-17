# Audio -> Napisy (lokalnie, kolejka + WebUI)

Aplikacja transkrypcji audio z kolejka zadan, podgladem postepu, `tok/s`, logami serwera oraz eksportem do:

- `txt`
- `srt`
- `docx`
- `rtf`

## Backendy wg systemu

- macOS (Apple Silicon): `mlx_audio` / modele MLX
- Linux + NVIDIA (np. RTX 5090): `faster-whisper` (CUDA)

To oznacza, ze projekt dziala na obu srodowiskach, ale modele w UI sa dobierane pod platforme.

## Linux (CachyOS + RTX) szybki start

```bash
cd qwen3-asr-local
chmod +x scripts/setup_cachyos.sh scripts/run_linux_webui.sh
./scripts/setup_cachyos.sh
./scripts/run_linux_webui.sh
```

WebUI:

`http://0.0.0.0:8787` (lub IP Twojego hosta)

Domyslny model na Linux:

`large-v3-turbo`

## macOS szybki start

```bash
cd qwen3-asr-local
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-macos.txt
python web_app.py --host 127.0.0.1 --port 8787
```

## CLI

```bash
python transcribe_subtitles.py /sciezka/do/audio.mp3 --language Polish
```

## WebUI funkcje

- upload wielu plikow
- kolejka zadan
- anulowanie zadania
- status workera (`WOLNY/ZAJETY`)
- realtime postep i metryki (`tok/s`, tokeny, czas)
- logi serwera na zywo
- pobieranie `txt/srt/docx/rtf`

## Wazne o modelach VibeVoice

`mlx-community/VibeVoice-Realtime-0.5B-4bit` nie jest modelem STT (to wariant streaming do generacji mowy), wiec aplikacja automatycznie przelacza go na model STT:

- na macOS: `mlx-community/VibeVoice-ASR-5bit`
- na Linux: domyslny model CUDA (np. `large-v3-turbo`)

## Git repo (lokalnie)

Jesli repo nie bylo zainicjalizowane:

```bash
git init
git add .
git commit -m "Initial cross-platform STT app"
```

## Next.js?

Na ten moment zostawilem obecne rozwiazanie (`Flask + Python backend + WebUI`), bo:

- ma gotowa kolejke/worker i callbacki postepu,
- latwiej je uruchomic na Linux + CUDA bez przepisywania inferencji,
- szybciej utrzymac stabilnosc.

Jesli chcesz, kolejnym krokiem moge dorobic osobny frontend w Next.js, ktory bedzie konsumowal istniejace API (`/api/jobs`, `/api/health`, `/api/models`) bez ruszania backendu GPU.
# ARS_gmina
