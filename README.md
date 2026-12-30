# Thai ASR Ensemble

ถอดเสียงภาษาไทยด้วย 3 โมเดล (VISAI, OpenThai2.1 Offline, Pathumma) แล้วโหวตทีละพยางค์ ช่วงที่ยังไม่แน่ใจจะไฮไลต์ให้คนฟังซ้ำ
แยกผู้พูด สรุปประชุมหรือบทเรียน และแก้ผลได้ในหน้าเว็บ ทุกขั้นทำงานในเครื่อง ไม่ส่งเสียงหรือข้อความออกไปไหน
รายละเอียดการออกแบบ สถานะ engine และลำดับงานอยู่ใน [HANDOFF.md](HANDOFF.md) ส่วนประวัติการเปลี่ยนแปลงอยู่ใน [LOG.md](LOG.md)

## ใช้งานประจำวัน (หน้าเว็บ)

ติดตั้งตามหัวข้อถัดไปให้ครบก่อน เปิดโปรแกรม Ollama ไว้ แล้วรัน:

```powershell
.\.venv\Scripts\python.exe -m thai_asr_ensemble web
```

ผลที่ควรได้: เบราว์เซอร์เปิด `http://127.0.0.1:8765/` (เข้าได้จากเครื่องนี้เท่านั้น) กด Ctrl+C เพื่อปิด

1. ลากไฟล์เสียงหรือวิดีโอมาวาง หรือเลือกไฟล์ที่อัดด้วย Meetily (`~/Music/meetily-recordings`) แล้วเลือกว่าเป็นประชุมหรือบรรยาย
2. รอผล: เสียง 47 นาทีใช้ราว 10 นาที (เครื่อง RTX 5060 8 GB, RAM 40 GB)
3. กดเวลาเพื่อฟัง กดคำสีแดงเพื่อเลือกคำที่ถูก กด "แก้" เพื่อพิมพ์เอง กดชื่อผู้พูดเพื่อเปลี่ยนชื่อ
4. ติ๊ก "ตรวจแล้ว" ในช่วงที่ฟังและแก้จนถูก หน้าเว็บจะบอกว่าระบบถอดผิดจริงกี่เปอร์เซ็นต์
5. กด "สรุปใหม่" หลังแก้ แล้วโหลด Word หรือ SRT

งานทั้งหมดเก็บใน `jobs/` (ไม่เข้า git) สรุปเขียนโดย AI ต้องกดเวลาฟังตรวจก่อนนำไปใช้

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

ผลที่ควรได้: `36 passed`

## ติดตั้ง engine

หน้าเว็บใช้ torch, NeMo, VISAI, OpenThai2.1 Offline, Pathumma, Nemotron และ Ollama ส่วน Typhoon, OpenThai Edge และ Streaming เป็นตัวเลือก ใช้ผ่าน `--engines` เท่านั้น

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

### OpenThai2.1 Offline, Pathumma และ Nemotron (GPU)

ไม่มีแพ็กเกจเพิ่ม ใช้ torch, transformers (หัวข้อ Typhoon) และ NeMo (หัวข้อ OpenThai Streaming) ชุดเดิม โมเดลดาวน์โหลดเองตอนใช้ครั้งแรกลง `$env:HF_HOME`

| ชื่อ | หน้าที่ | ขนาด | เวลากับเสียง 47 นาที | ไลเซนส์ |
| --- | --- | --- | --- | --- |
| `openthai_offline` | ถอดเสียง | 3.1 GB | 123 วินาที | OpenThai Community License 1.1 ใช้เชิงพาณิชย์ฟรีถ้ารายได้ไม่เกิน 10 ล้าน USD/ปี |
| `pathumma` | ถอดเสียง | 2.4 GB | 52 วินาที | CC BY 4.0 (NECTEC) |
| Nemotron-3-Diarization | แยกผู้พูด (`--speakers`) | 0.4 GB | 10 วินาที | OpenMDW 1.1 (NVIDIA) |

```powershell
$env:HF_HOME = "$PWD\.hf"; .\.venv\Scripts\python.exe -m thai_asr_ensemble transcribe work/test --engines openthai_offline,pathumma
```

ผลที่ควรได้: `wrote work\test\segments_hyps.json`

### โมเดลสรุป (Ollama)

ใช้ `gemma4:26b-32K` คือ `gemma4:26b` (18 GB) ที่ตั้ง context เป็น 32K สร้างครั้งเดียว:

```powershell
ollama pull gemma4:26b
```

```powershell
Set-Content -Encoding ascii Modelfile "FROM gemma4:26b`nPARAMETER num_ctx 32768"; ollama create gemma4:26b-32K -f Modelfile; Remove-Item Modelfile
```

ผลที่ควรได้: `ollama list` มี `gemma4:26b-32K` เปลี่ยนโมเดลได้ที่ `DEFAULT_MODEL` ใน `thai_asr_ensemble/summarize.py` (ผลเทียบอยู่ใน LOG)
ถ้าสรุปไม่สำเร็จ บทถอดยังอยู่ครบ กด "ลองใหม่" ได้เลย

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

รันโดยไม่ใช้หน้าเว็บ: ไม่ต้องใส่ `--engines` จะได้ 3 ตัวหลัก และใส่ `--speakers` เพื่อแยกผู้พูด

คำสั่งย่อยอื่นๆ: `prepare`, `transcribe`, `combine`, `apply-decisions`, `eval` (ดูได้ด้วย `-h`)

## License

โค้ดใน repo นี้ใช้ MIT (ดู [LICENSE](LICENSE)) ส่วนโมเดลแต่ละตัวใช้ license ของตัวเอง ดูได้ในตารางของ [HANDOFF.md](HANDOFF.md) ข้อ 4 และในหัวข้อ engine ข้างบน ถ้านำไปให้บริการต้องแสดงเครดิต "Powered by VISAI OpenSpeech" และ Pathumma (NECTEC)
