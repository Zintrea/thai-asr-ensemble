# LOG

วิธีติดตั้งและรันอยู่ใน [README.md](README.md) ส่วนแผนงานอยู่ใน [HANDOFF.md](HANDOFF.md)

## 2026-12-10

- รับโค้ดจาก HANDOFF แล้ว `git init -b dev` จากนั้น commit แรก
- สร้าง `.venv` (Python 3.12.10) แล้วติดตั้ง pythainlp 5.4.1, python-crfsuite 0.9.12, python-docx 1.2.0, RapidFuzz 3.14.7, pytest 9.2.0
- `pytest -q` ได้ 19 passed
- รัน combine กับข้อมูลจำลองผ่าน `out_demo/transcript.docx` มีไฮไลต์ 6 run (เหลือง 3, ฟ้า 1, ชมพู 2) และตารางรายการต้องฟังซ้ำ 1 รายการ (00:00:13–00:00:18, ตัวเลือก ครับ/ค่ะ/คะ)
- สภาพเครื่อง: ffmpeg 8.1.1, RTX 5060 Laptop 8 GB (driver 610.91), LM Studio ยังไม่เปิด (:1234 ไม่ตอบ)
- HANDOFF ขั้น 3 (Typhoon Whisper):
  - ติดตั้ง torch 2.12.1+cu130 (`cuda.is_available()` เป็น True, capability (12, 0), ลองคูณเมทริกซ์ fp16 บน GPU ผ่าน) และ transformers 5.27.0 (ได้ numpy 2.5.5, huggingface_hub 2.6.0 ติดมาด้วย)
  - ดาวน์โหลด typhoon-ai/typhoon-whisper-large-v3 ลง `.hf/` ขนาด 5.8 GiB
  - เสียงทดสอบ `samples/tts_th.mp3` (40.7 วินาที) เป็นเสียงสังเคราะห์จาก edge-tts เสียง th-TH-NiwatNeural บทเฉลยอยู่ที่ `samples/tts_th_ref.txt` (ทั้งสองไฟล์ไม่เข้า git)
  - `prepare` ตัดได้ 5 clip จากนั้น `transcribe --engines typhoon` ใช้เวลา 64.6 วินาที (รวมโหลดโมเดล) VRAM ก่อนรัน 0 MiB สูงสุด 7890 / 8151 MiB
  - CER 3.52% กับเสียงสังเคราะห์ ผิดที่ เซิร์ฟเวอร์→Server, คลาวด์→คราว, วาระถัดไป→วารถรรพ์ ได้ไป
  - transformers เตือนว่า `torch_dtype` ถูก deprecate แล้วให้ใช้ `dtype` แทน (ยังรันได้)
- HANDOFF ขั้น 4 (OpenThai2.1) ทำทั้งสองรุ่นตามที่ผู้ใช้เลือก:
  - Edge: ติดตั้ง onnxruntime 1.32.0, sentencepiece 0.2.3, soundfile 0.14.0 แล้วดาวน์โหลด `onnx/` (หัว TDT) 135 MB ที่ revision c4124d6 อ่าน `edge_onnx.py` ครบก่อนใช้ เพิ่ม engine `openthai_edge`
  - Streaming: ติดตั้ง nemo-toolkit[asr] 3.0.0 โดยล็อก torch 2.12.1 ไว้ (`pip check` ไม่เจอปัญหา) และดาวน์โหลด .nemo 2.4 GiB จากนั้นแก้ `engines/openthai.py` ตาม model card ให้ส่ง numpy array พร้อม `target_lang="th-mix"`, ตั้ง look-ahead [56,13], `max_symbols=2` และแปลง ํา เป็น ำ
  - เพิ่ม test ของ adapter 2 ข้อ (ใช้โมเดลปลอม) ตอนนี้ `pytest -q` ได้ 21 passed
  - ผลกับ `work/test` (เสียงสังเคราะห์ 40.7 วินาที) วัดภายใน process ด้วย peak working set และวัด VRAM ด้วย nvidia-smi:

    | engine | เวลารวม | RAM สูงสุด | VRAM สูงสุด | CER |
    | --- | --- | --- | --- | --- |
    | typhoon | 64.6 s | ไม่ได้วัด | 7890 MiB | 3.52% |
    | openthai_edge | 1.4 s | 386 MB | 0 | 3.52% |
    | openthai (Streaming, th-mix) | 73.7 s (ถอดจริง ~1.4 s ที่เหลือเป็นเวลาโหลด) | 3670 MB | 5096 MiB | 9.21% |

  - CER ของ Streaming ส่วนหนึ่งสูงเพราะ `th-mix` เขียนคำอังกฤษเป็นอักษรละติน (percent, campaign online, IT) ขณะที่บทเฉลยเขียนเป็นไทย ส่วนที่ผิดจริงคือ หน้า→น่า, เดือนที่แล้ว→ดื่นที่, ขอไว้→เขาไว้, เซิร์ฟเวอร์→เซอร์ฟัลเวอร์
  - ทุก engine ฟัง คลาวด์ เป็น คราว และ วาระถัดไป ผิดเหมือนกันหมด ซึ่งการโหวตจับกรณีแบบนี้ไม่ได้

## 2026-12-11

- HANDOFF ขั้น 5 (VISAI) รันบน CPU ตามที่ผู้ใช้เลือก:
  - สร้าง venv แยก `.venv-visai` แล้วติดตั้ง speech-inference-server ที่ commit 0e972c6 (ได้ onnxruntime 1.32.0, huggingface_hub 1.33.0 มาด้วย) เหตุที่แยกเพราะ server ต้องใช้ huggingface_hub รุ่นต่ำกว่า 2
  - เขียน `engines/visai.py` ใหม่ทั้งไฟล์ เปลี่ยนจาก HTTP client ที่เป็น placeholder มาเป็น subprocess ที่เรียก `python -m speech_server transcribe` ใช้โหมด decoder + beam 4, `lang=th` และล็อกโมเดลไว้ที่ revision 3305a4c
  - เพิ่มตัวกันวน `has_loop()`: ถ้าเจอท่อน 4 พยางค์ขึ้นไปซ้ำติดกัน 3 ครั้งขึ้นไป จะถอด clip นั้นใหม่ด้วยโหมด ctc (เพิ่ม test 2 ข้อ ตอนนี้ได้ 23 passed)
  - โมเดลดาวน์โหลดเองตอนรันครั้งแรก ได้ 3.4 GiB ใน `.hf/visai/` (ครั้งแรกใช้ 71.4 วินาทีรวมเวลาดาวน์โหลด)
  - ผลกับ `work/test`: เวลารวมของ engine 5.1 วินาที (ถอดจริง 1.9 วินาที, เร็วกว่า real time 20 เท่า) RAM สูงสุด 2367 MB และไม่เจอ clip ที่วน
  - CER กับเสียงสังเคราะห์: visai 2.85%, typhoon 3.52%, openthai_edge 3.52%, openthai 9.21% มี visai ตัวเดียวที่ฟัง คลาวด์ ออก (เขียนเป็น cloud) แต่ยังฟัง วาระถัดไป ผิดเป็น วารสารได้ไป
- HANDOFF ขั้น 6 (รันครบทุกขั้น) ตามที่ผู้ใช้เลือก ได้แก่ OpenThai รุ่น Edge, LLM ผ่าน Ollama 0.40.5 และใช้ไฟล์ `samples/tts_th.mp3` อย่างเดียวเพราะยังไม่มีไฟล์เสียงจริง:
  - ดาวน์โหลดโมเดลเพิ่ม 2 ตัวลง `~/.ollama/models` (อยู่นอกโปรเจกต์ เก็บที่เดียวกับโมเดลเดิม) คือ `hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M` 2.5 GB และ `qwen3.5:9b` 6.6 GB
  - qwen3.5:4b และ gemma4:e4b คิดก่อนตอบจนใช้ 8 token หมด จึงได้คำตอบว่าง ลองส่ง `think: false` แล้วไม่ได้ผล ส่วน `reasoning_effort: "none"` ได้ผล จึงแก้ `adjudicate.py` ให้ส่งค่านี้ และเพิ่ม test 1 ข้อ ตอนนี้ได้ 24 passed
  - คำสั่ง `run samples/tts_th.mp3 --out out_step6/qwen35_4b --engines visai,openthai_edge,typhoon --llm-url http://localhost:11434/v1 --llm-model qwen3.5:4b --claude-export` ได้ exit 0 ใช้เวลา 120 วินาที (รันตอนที่ยังดาวน์โหลดโมเดลอยู่) Ollama โหลดโมเดลตอนถึงขั้น combine เท่านั้น จึงไม่แย่ง VRAM กับ Typhoon
  - เอาผลถอดเสียงชุดเดียวกันมา combine โดยเปลี่ยนผู้ตัดสินไปเรื่อยๆ มีช่วงที่ engine ถอดไม่ตรงกัน 2 ช่วง คือ ทอ/ทอล์ก/tiktok (เฉลยคือ TikTok) และ สาร/(ว่าง)/ถรรพ์ (เฉลยคือ วาระถัดไป ซึ่งไม่มีตัวเลือกไหนถูก):

    | ผู้ตัดสิน | ช่วง 1 | ช่วง 2 | เหลือให้คนฟัง | เวลา combine | CER |
    | --- | --- | --- | --- | --- | --- |
    | Claude | tiktok | 0 (ไม่แน่ใจ) | 1 | - | 1.84% |
    | gemma4:e4b | ทอ | (ว่าง) | 0 | 14.2 s | 2.18% |
    | ไม่ใช้ LLM | - | - | 2 | 1.1 s | 2.35% |
    | qwen3.5:9b | ไม่ตัดสิน | ไม่ตัดสิน | 2 | 8.5 s | 2.35% |
    | typhoon2.5-qwen3-4b | ไม่ตัดสิน | ไม่ตัดสิน | 2 | 7.2 s | 2.35% |
    | qwen3.5:4b | ไม่ตัดสิน | ถรรพ์ | 1 | อยู่ในเวลา run | 2.68% |

    ส่วน visai ตัวเดี่ยวได้ 2.85%
  - ไม่มี LLM ในเครื่องตัวไหนเลือก tiktok ได้ถูก gemma4 ได้ CER ดีขึ้นเพราะลบพยางค์ที่ผิดทิ้ง ไม่ได้เพราะเลือกถูก ส่วน qwen3.5:4b ทำให้ผลแย่ลง ข้อมูลแค่ 2 ช่วงยังสรุปไม่ได้ว่าตัวไหนดีกว่า
  - Claude ตัดสินหลังจากเห็นบทเฉลยไปแล้ว ผลของแถว Claude จึงวัดแบบเป็นกลางไม่ได้
- ถัดไป: HANDOFF ขั้น 7 (ชุดเฉลยเสียงจริง 30 นาที) แล้วใช้ผลนั้นเลือก LLM กับ OpenThai รุ่นที่จะใช้จริง
- เตรียม repo สำหรับเปิดเป็น public:
  - สำรองประวัติเดิมไว้ใน branch local ชื่อ `backup/pre-public` (ไม่ push)
  - ตั้งอีเมลของ repo นี้เป็น noreply ของ GitHub
  - เอาข้อมูลส่วนตัวออกจาก HANDOFF, LOG, README และ .gitignore
  - เพิ่ม LICENSE (MIT)
  - ยุบ dev ให้เหลือ commit เดียว
