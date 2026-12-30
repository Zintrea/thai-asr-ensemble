# Thai ASR Ensemble

ถอดเสียงภาษาไทยด้วย 3 โมเดล (VISAI, OpenThai2.1 Offline, Pathumma) แล้วโหวตทีละพยางค์ ช่วงที่ยังไม่แน่ใจจะไฮไลต์ให้คนฟังซ้ำ
แยกผู้พูด สรุปประชุมหรือบทเรียน และแก้ผลได้ในหน้าเว็บ ทุกขั้นทำงานในเครื่อง ไม่ส่งเสียงหรือข้อความออกไปไหน
รายละเอียดการออกแบบ สถานะ engine และลำดับงานอยู่ใน [HANDOFF.md](docs/HANDOFF.md) ส่วนประวัติการเปลี่ยนแปลงอยู่ใน [LOG.md](docs/LOG.md)

## ใช้งานประจำวัน (หน้าเว็บ)

ดับเบิลคลิก `ถอดเสียง.bat` (ติดตั้งตามหัวข้อถัดไปให้ครบก่อน)

ผลที่ควรได้: Ollama เปิดเอง และเบราว์เซอร์เปิด `http://127.0.0.1:8765/` (เข้าได้จากเครื่องนี้เท่านั้น) ปิดหน้าต่างสีดำเพื่อปิดโปรแกรม

1. ลากไฟล์เสียงหรือวิดีโอมาวาง หรือเลือกไฟล์ที่อัดด้วย Meetily (`~/Music/meetily-recordings`) แล้วเลือกชนิด (18 ชนิด เช่น ประชุมโครงงาน ติวสอบ ปรึกษาอาจารย์ สัมภาษณ์งาน หรือกำหนดหัวข้อเอง) ชนิดมีผลแค่หัวข้อในสรุป เปลี่ยนทีหลังในหน้างานแล้วกด "สรุปใหม่" ได้ แก้รายการชนิดได้ใน `thai_asr_ensemble/kinds.py`
2. รอผล: เสียง 47 นาทีใช้ราว 10 นาที (เครื่อง RTX 5060 8 GB, RAM 40 GB)
3. กดเวลาเพื่อฟัง กดคำสีแดงเพื่อเลือกคำที่ถูก กด "แก้" เพื่อพิมพ์เอง กดชื่อผู้พูดเพื่อเปลี่ยนชื่อ
4. ติ๊ก "ตรวจแล้ว" ในช่วงที่ฟังและแก้จนถูก หน้าเว็บจะบอกว่าระบบถอดผิดจริงกี่เปอร์เซ็นต์
5. กด "สรุปใหม่" หลังแก้ แล้วโหลด Word หรือ SRT หรือกด "คัดลอกบทถอด" เพื่อคัดลอกทั้งไฟล์พร้อมเวลาและชื่อผู้พูด (มี "โหลด TXT" ด้วย)
6. ถ้าสรุปไม่ดีพอ กด "คัดลอก prompt" ใต้สรุป วางใน ChatGPT, Claude หรือ Gemini แล้วกด "วางคำตอบกลับ" (บทถอดจะออกจากเครื่อง ห้ามใช้กับเรื่องที่เป็นความลับ)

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

### torch, transformers และ NeMo (GPU, ทดสอบแล้วบน RTX 5060)

RTX 5060 (Blackwell) ต้องใช้ torch ที่ build กับ CUDA 12.8 ขึ้นไป คำสั่งที่สามล็อก torch ไว้ไม่ให้ NeMo เปลี่ยนรุ่น

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.12.1" --index-url https://download.pytorch.org/whl/cu130
```

```powershell
.\.venv\Scripts\python.exe -m pip install "transformers==5.27.0"
```

```powershell
.\.venv\Scripts\python.exe -m pip install "nemo-toolkit[asr]==3.0.0" "torch==2.12.1" --extra-index-url https://download.pytorch.org/whl/cu130
```

### VISAI OpenSpeech (CPU) ชื่อ engine `visai`

VISAI ใช้ inference server ของตัวเอง ติดตั้งใน venv แยก (`.venv-visai`) เพราะต้องใช้ huggingface_hub รุ่นต่ำกว่า 2 engine จะเรียกคำสั่ง `transcribe` ของ server ผ่าน subprocess จึงไม่ต้องเปิด server หรือตั้ง API key

```powershell
py -3.12 -m venv .venv-visai
```

```powershell
.\.venv-visai\Scripts\python.exe -m pip install "speech-inference-server[cpu] @ git+https://github.com/visai-ai/visai-openspeech-inference-server@0e972c61dd02bb498faddd049de19e304f999ffe"
```

โมเดล 3.5 GB ดาวน์โหลดเองตอนใช้ครั้งแรกลง `.hf/visai/` ใช้โหมด Performance (beam 4) และถ้าเจอ clip ที่วนซ้ำจะถอดใหม่ด้วยโหมด ctc ให้เอง

ไลเซนส์โมเดลคือ CC BY-SA 4.0 ถ้าใช้ในแอปหรือบริการต้องใส่เครดิตว่า "Powered by VISAI OpenSpeech"

### OpenThai2.1 Offline, Pathumma และ Nemotron (GPU)

ไม่มีแพ็กเกจเพิ่ม โมเดลดาวน์โหลดเองตอนใช้ครั้งแรกลง `.hf/`

| ชื่อ | หน้าที่ | ขนาด | เวลากับเสียง 47 นาที | ไลเซนส์ |
| --- | --- | --- | --- | --- |
| `openthai_offline` | ถอดเสียง | 3.1 GB | 123 วินาที | OpenThai Community License 1.1 ใช้เชิงพาณิชย์ฟรีถ้ารายได้ไม่เกิน 10 ล้าน USD/ปี |
| `pathumma` | ถอดเสียง | 2.4 GB | 52 วินาที | CC BY 4.0 (NECTEC) |
| Nemotron-3-Diarization | แยกผู้พูด (`--speakers`) | 0.4 GB | 10 วินาที | OpenMDW 1.1 (NVIDIA) |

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

## รันโดยไม่ใช้หน้าเว็บ

```powershell
$env:PYTHONUTF8 = "1"; $env:HF_HOME = "$PWD\.hf"; .\.venv\Scripts\python.exe -m thai_asr_ensemble run "ไฟล์เสียง.m4a" --out out_test --speakers
```

ผลที่ควรได้: `out_test/` มี `transcript.json`, `transcript.srt`, `transcript.docx` และข้อความ `needs human review: N spans`

ให้ LLM ในเครื่องเลือกคำในช่วงที่ engine ไม่ตรงกันได้ด้วย `--llm-url http://localhost:11434/v1 --llm-model gemma4:e4b` แต่ผลทดสอบใน LOG ยังไม่ดีพอที่จะเปิดเป็นค่าเริ่มต้น

ลองขั้นโหวตโดยไม่ต้องมีโมเดล:

```powershell
$env:PYTHONUTF8 = "1"; .\.venv\Scripts\python.exe -m thai_asr_ensemble combine examples/sample_segments_hyps.json --out out_demo
```

ผลที่ควรได้: ข้อความ `needs human review: 1 spans`

คำสั่งย่อยอื่นๆ: `prepare`, `transcribe`, `combine`, `apply-decisions`, `eval` (ดูได้ด้วย `-h`)

## License

โค้ดใน repo นี้ใช้ MIT (ดู [LICENSE](LICENSE)) ส่วนโมเดลแต่ละตัวใช้ license ของตัวเอง ดูได้ในหัวข้อ engine ข้างบน ถ้านำไปให้บริการต้องแสดงเครดิต "Powered by VISAI OpenSpeech" และ Pathumma (NECTEC)
