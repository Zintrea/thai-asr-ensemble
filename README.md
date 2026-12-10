# Thai ASR Ensemble

ถอดเสียงภาษาไทยด้วย 3 โมเดล แล้วโหวตทีละพยางค์ ช่วงที่ยังไม่แน่ใจจะไฮไลต์ให้คนฟังซ้ำ
รายละเอียดการออกแบบ สถานะ engine และลำดับงานอยู่ใน [HANDOFF.md](HANDOFF.md) ส่วนประวัติการเปลี่ยนแปลงอยู่ใน [LOG.md](LOG.md)

## ติดตั้ง (Windows, PowerShell)

ต้องมี Python 3.12 และ ffmpeg อยู่ใน PATH

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ตรวจการติดตั้ง:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

ผลที่ควรได้: `24 passed`

## ติดตั้ง engine

### Typhoon Whisper (GPU, ทดสอบแล้วบน RTX 5060)

RTX 5060 (Blackwell) ต้องใช้ torch ที่ build กับ CUDA 12.8 ขึ้นไป

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.12.1" --index-url https://download.pytorch.org/whl/cu130
```

```powershell
.\.venv\Scripts\python.exe -m pip install "transformers==5.27.0"
```

ก่อนรัน engine ทุกครั้งให้ตั้งตำแหน่ง cache ของโมเดลไว้ในโปรเจกต์ (`.hf/` ไม่เข้า git) ครั้งแรกจะดาวน์โหลดโมเดลขนาด 6.2 GB

```powershell
$env:HF_HOME = "$PWD\.hf"
```

ทดสอบ:

```powershell
.\.venv\Scripts\python.exe -m thai_asr_ensemble prepare samples/tts_th.mp3 --out work/test
```

```powershell
.\.venv\Scripts\python.exe -m thai_asr_ensemble transcribe work/test --engines typhoon
```

ผลที่ควรได้: `wrote work\test\segments_hyps.json` (เสียงยาว 40 วินาทีใช้เวลาราว 65 วินาที รวมเวลาโหลดโมเดล)

### OpenThai2.1 Edge (CPU, ONNX) ชื่อ engine `openthai_edge`

```powershell
.\.venv\Scripts\python.exe -m pip install "onnxruntime==1.32.0" sentencepiece soundfile
```

```powershell
.\.venv\Scripts\python.exe -m thai_asr_ensemble transcribe work/test --engines openthai_edge
```

ผลที่ควรได้: `wrote work\test\segments_hyps.json` ครั้งแรกจะดาวน์โหลดไฟล์ราว 142 MB (ล็อก revision ไว้ใน `engines/openthai_edge.py`) ใช้เวลาราว 2 วินาที

### OpenThai2.1 Streaming (GPU, NeMo) ชื่อ engine `openthai`

ต้องติดตั้ง torch ตามหัวข้อ Typhoon ก่อน แล้วล็อก torch ไว้ไม่ให้ NeMo เปลี่ยนรุ่น

```powershell
.\.venv\Scripts\python.exe -m pip install "nemo-toolkit[asr]==3.0.0" "torch==2.12.1" --extra-index-url https://download.pytorch.org/whl/cu130
```

```powershell
.\.venv\Scripts\python.exe -m thai_asr_ensemble transcribe work/test --engines openthai
```

ผลที่ควรได้: `wrote work\test\segments_hyps.json` ครั้งแรกจะดาวน์โหลดไฟล์ .nemo ขนาด 2.56 GB ใช้เวลาราว 75 วินาที ซึ่งส่วนใหญ่หมดไปกับการโหลดโมเดล

### VISAI OpenSpeech (CPU) ชื่อ engine `visai`

VISAI ใช้ inference server ของตัวเอง ติดตั้งใน venv แยก (`.venv-visai`) เพราะต้องใช้ huggingface_hub รุ่นต่ำกว่า 2 engine จะเรียกคำสั่ง `transcribe` ของ server ผ่าน subprocess จึงไม่ต้องเปิด server หรือตั้ง API key

```powershell
py -3.12 -m venv .venv-visai
```

```powershell
.\.venv-visai\Scripts\python.exe -m pip install "speech-inference-server[cpu] @ git+https://github.com/visai-ai/visai-openspeech-inference-server@0e972c61dd02bb498faddd049de19e304f999ffe"
```

```powershell
.\.venv\Scripts\python.exe -m thai_asr_ensemble transcribe work/test --engines visai
```

ผลที่ควรได้: `wrote work\test\segments_hyps.json` ครั้งแรกจะดาวน์โหลดโมเดล 3.5 GB ลง `.hf/visai/` ครั้งต่อไปใช้เวลาราว 5 วินาที ใช้โหมด Performance (beam 4) และถ้าเจอ clip ที่วนซ้ำจะถอดใหม่ด้วยโหมด ctc ให้เอง

ไลเซนส์โมเดลคือ CC BY-SA 4.0 ถ้าใช้ในแอปหรือบริการต้องใส่เครดิตว่า "Powered by VISAI OpenSpeech"

### LLM ผู้ตัดสิน (Ollama, ไม่บังคับ)

ใช้เลือกคำในช่วงที่ engine ถอดไม่ตรงกัน ทดสอบแล้วกับ `qwen3.5:4b`, `gemma4:e4b`, `qwen3.5:9b`, `hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M` (ผลเทียบอยู่ใน LOG) โค้ดส่ง `reasoning_effort: "none"` ไปปิดโหมดคิด ไม่อย่างนั้นโมเดลพวกนี้จะตอบว่าง

```powershell
ollama pull gemma4:e4b
```

```powershell
ollama serve
```

อย่าโหลดโมเดลค้างไว้ก่อนรัน Ollama จะโหลดเองตอนถึงขั้น combine ซึ่ง Typhoon ถอดเสร็จและคืน VRAM แล้ว

## รัน

ลอง combine กับข้อมูลจำลอง (ไม่ต้องมีโมเดล):

```powershell
$env:PYTHONIOENCODING = "utf-8"; .\.venv\Scripts\python.exe -m thai_asr_ensemble combine examples/sample_segments_hyps.json --out out_demo --claude-export
```

ผลที่ควรได้: `out_demo/` มี `transcript.json`, `transcript.srt`, `transcript.docx`, `claude_decisions.json` และข้อความ `needs human review: 1 spans`

รันครบทุกขั้นกับไฟล์เสียงจริง (ต้องติดตั้ง engine ข้างบนก่อน, ไม่ใส่ `--llm-url` ก็ได้ ช่วงที่ไม่ตรงกันจะไปรอให้คนฟัง):

```powershell
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HOME = "$PWD\.hf"; .\.venv\Scripts\python.exe -m thai_asr_ensemble run samples/tts_th.mp3 --out out_step6/run --engines visai,openthai_edge,typhoon --llm-url http://localhost:11434/v1 --llm-model gemma4:e4b --claude-export
```

ผลที่ควรได้: `out_step6/run/` มี `transcript.json`, `transcript.srt`, `transcript.docx`, `claude_decisions.json` และข้อความ `needs human review: N spans` (เสียง 40 วินาทีใช้ราว 90 วินาที ส่วนใหญ่เป็นเวลาโหลดโมเดล)

คำสั่งย่อยอื่นๆ: `prepare`, `transcribe`, `combine`, `apply-decisions`, `eval` (ดูได้ด้วย `-h`)

## License

โค้ดใน repo นี้ใช้ MIT (ดู [LICENSE](LICENSE)) ส่วนโมเดลแต่ละตัวใช้ license ของตัวเอง ดูได้ในตารางของ [HANDOFF.md](HANDOFF.md) ข้อ 4 และในหัวข้อ VISAI ข้างบน
