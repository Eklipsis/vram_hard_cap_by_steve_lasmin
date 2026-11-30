# VRAM Hard Cap (PyTorch) by_steve_lasmin

Жёстко ограничивает аллокатор CUDA PyTorch через `torch.cuda.set_per_process_memory_fraction()` без правки файлов ядра ComfyUI. Создана и проверена для тяжёлых 2-стадийных видео-пайплайнов (таких как **LTX-2.5 22B Distilled INT8**), чтобы видеокарта не забивалась на 100% и не вешала Windows.

---

## ОБЯЗАТЕЛЬНЫЕ условия работы (MUST-DO)

1. **ОБЯЗАТЕЛЬНО запускай ComfyUI с флагом `--disable-dynamic-vram`:**
   Новый механизм Dynamic VRAM (`comfy-aimdo`) выделяет память мимо аллокатора PyTorch, из-за чего `set_per_process_memory_fraction` не сработает на Stage 2.
2. **НЕ используй ноду `BlockSwapLTX` (`ComfyUI-JITBlockSwap`) вместе с этой нодой:**
   В связке с `--disable-dynamic-vram` она вызывает `CUDA error: invalid argument` (`cudaErrorInvalidValue`) и вообще не нужна — ComfyUI сам чисто стримит слои по шине PCIe под этим лимитом. **Удали или забайпаси `BlockSwapLTX`.**
3. **Не используй `--lowvram` на картах 16 ГБ:**
   В обычном режиме ComfyUI сам делает частичный офлоад, а `--lowvram` + `--cache-none` на Windows может провоцировать `mmap` `access violation` на файлах 20+ ГБ.

### Рекомендуемая строка запуска (Windows Portable)
```bat
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --disable-dynamic-vram --disable-smart-memory --disable-xformers --cache-none
```
*Переопределение стартового лимита в `.bat`:* `set COMFY_VRAM_LIMIT_GB=14.4`

---

## Куда ставить ноду в workflow

1. **Сразу после загрузчика диффузионной модели (`UNETLoader` / `Load Diffusion Model`):**
   `UNETLoader` -> **`VRAM Hard Cap (PyTorch) by_steve_lasmin`** (`any_input` -> `any_output`) -> LoRA / сэмплер.
2. **Сразу после загрузчика текстового энкодера (`CLIPLoader` / `GPUCLIPLoader`):**
   `GPUCLIPLoader` -> **`VRAM Hard Cap (PyTorch) by_steve_lasmin`** (`any_input` -> `any_output`) -> `CLIPTextEncode`.

---

## Рекомендуемые значения `limit_gib` по объёму видеокарты

| Видеокарта | Примеры GPU | Рекомендуемый `limit_gib` | Советы |
| :--- | :--- | :--- | :--- |
| **16 ГБ** | RTX 4070 Ti SUPER, 4080, 5070 Ti | **`14.0 – 14.4`** | Проверенная точка (`14.4` = `fraction 0.9005`). |
| **12 ГБ** | RTX 3060 12G, 4070, 4070 SUPER | **`10.2 – 10.6`** | Используй тайловый VAE-декодер на высоком разрешении. |
| **8 ГБ** | RTX 3070, 4060, 3060 Ti | **`6.4 – 6.8`** | Обязательно тайловый VAE-декодер и отключение аппаратного ускорения в браузере. |
| **Любая** | Снять лимит | **`0.0`** | Возвращает `fraction = 1.0`. |

---

## Тестовый стенд и замеры (LTX-2.5 · 15s / 1280×1920 px)

* **Конфигурация:** RTX 4070 Ti SUPER 16 ГБ VRAM · Intel i9-10900K · 64 ГБ RAM · ComfyUI `0.46.0` (PyTorch `2.13.0+cu130`, Python `3.13.12`)
* **Прогон 1 (1x сэмплер):** Stage 1 `1m 17s` (`9.63s/it`) · Stage 2 `2m 13s` (`44.39s/it`) · **Итого `332.82 s`**
* **Прогон 2 (`res_2s`):** Stage 1 `2m 44s` (`20.55s/it`) · Stage 2 `2m 13s` (`44.47s/it`) · **Итого `431.35 s`**
* **Прогон 3 (1x сэмплер):** Stage 1 `1m 17s` (`9.63s/it`) · Stage 2 `2m 12s` (`44.19s/it`) · **Итого `365.68 s`**

![GPU-Z Telemetry Under Load](gpu-z-benchmark.png)

---

## Автор и ссылки
* **Автор:** Steve Lasmin (`Eklipsis` / PublisherID: `stevelasmin4real`)
* **YouTube:** https://www.youtube.com/stevelasmin
* **Boosty:** https://boosty.to/stevelasmin
* **Email:** real.eclipse@gmail.com
