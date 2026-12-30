# HANDOFF: ระบบถอดเสียงภาษาไทยแบบหลายโมเดล (Thai ASR Ensemble)

ส่งมอบ: 10 ธ.ค. 2569 จาก Claude (แชต) ให้ Claude Code บนโน้ตบุ๊ก (RTX 5060 8GB, RAM 40GB)
อ่านไฟล์นี้ก่อนเริ่มงาน แล้วทำตาม "ลำดับงาน" ทีละขั้น

> **สถานะ 31 ธ.ค. 2569:** ขั้น 1-6 เสร็จแล้ว engine หลักเปลี่ยนเป็น VISAI + OpenThai2.1 Offline + Pathumma
> มีการแยกผู้พูด (`diarize.py`) สรุป (`summarize.py`) และหน้าเว็บ (`web.py`, `web.html`) แล้ว วิธีใช้อยู่ใน [README.md](../README.md) ผลวัดอยู่ใน [LOG.md](LOG.md)
> Typhoon Whisper, OpenThai2.1 Streaming และ Edge ถูกถอดออกแล้วเพราะแพ้ชุดนี้ โค้ดเดิมอยู่ใน commit 5c37d4a
> ข้อ 2 ถึง 5 ข้างล่างเป็นบันทึกตอนส่งมอบ ขั้น 7 ยังขาดบทเฉลยที่คนตรวจ ทำได้ในหน้าเว็บโดยติ๊ก "ตรวจแล้ว"

## 1. เป้าหมาย

ถอดเสียงภาษาไทยให้แม่นที่สุด โดยใช้แนวคิดเดียวกับระบบอ่าน PDF หลายเครื่องมือ:
ให้โมเดลถอดเสียงแบบเปิด 3 ตัวถอดไฟล์เดียวกัน แล้วโหวตทีละพยางค์
ช่วงที่โมเดลไม่ตรงกันให้ LLM **เลือกจากตัวเลือกที่โมเดลเสนอเท่านั้น**
ช่วงที่ยังไม่มั่นใจให้ไฮไลต์พร้อมเวลา เพื่อให้คนกดฟังซ้ำ
ทุกช่วงของผลลัพธ์ต้องย้อนกลับไปดูได้ว่ามาจากโมเดลไหน และตัดสินด้วยวิธีใด (vote, llm, claude หรือ human)

ไฟล์เสียงที่เป็นความลับต้องประมวลผลบนเครื่องเท่านั้น

## 2. สถานะตอนส่งมอบ

| ส่วน | สถานะ |
| --- | --- |
| ปรับข้อความไทยให้อยู่รูปแบบเดียวกัน (`normalize.py`) | เสร็จ มี test |
| จัดเรียงและโหวตแบบ ROVER ระดับพยางค์ (`align.py`) | เสร็จ มี test |
| LLM เลือกจากตัวเลือก (`adjudicate.py`) และส่งให้ Claude Code ตัดสิน | เสร็จ มี test กับ backend จำลอง ยังไม่ได้ต่อ LM Studio จริง |
| ตัดเสียงตามช่วงเงียบด้วย ffmpeg (`vad.py`) | เสร็จ มี test กับเสียงสังเคราะห์ |
| export .json .srt .docx (`export.py`) | เสร็จ มี test และเปิดดู docx แล้ว |
| แปลงกลับเป็นรูปแบบอ่านง่าย (`display.py`) | เสร็จ มี test |
| วัด CER (`evaluate.py`) | เสร็จ มี test |
| engine: Typhoon Whisper (`engines/typhoon_whisper.py`) | เขียนตาม transformers pipeline มาตรฐาน **ยังไม่ได้รันจริง** |
| engine: OpenThai2.1 (`engines/openthai.py`) | **ต้องตรวจ** ชื่อ argument ภาษาในการเรียก `transcribe()` กับ model card |
| engine: VISAI (`engines/visai.py`) | **placeholder** ต้องแก้ endpoint และ field ตาม README ของ server |

ผล test บนคลาวด์ตอนส่งมอบ: `pytest -q` → 19 passed
ข้อจำกัด: คลาวด์ที่ใช้เขียนโค้ดเชื่อม Hugging Face ไม่ได้ จึงยังไม่เคยรันกับโมเดลจริง

## 3. โครงสร้างไฟล์

```
thai_asr_ensemble/
  __main__.py      CLI: prepare / transcribe / combine / apply-decisions / eval / run
  normalize.py     รูปแบบกลางสำหรับโหวต (ตัวเลขเป็นคำ, ๆ ขยาย, ตัดวรรคตอน, ตัด syllable)
  align.py         confusion network + vote + หา span สีแดง
  adjudicate.py    prompt ให้ LLM ตอบเป็นเลข, OpenAI-compatible backend, export ให้ Claude
  pipeline.py      รวมทุกขั้นต่อ segment, apply-decisions, review_items
  display.py       แปลงกลับ: ตัวเลข >= 10 เป็นเลขอารบิก, คำซ้ำเป็น ๆ, ตัวพิมพ์อังกฤษ
  export.py        json (ร่องรอยครบ), srt, docx (ไฮไลต์ + ตารางรายการต้องฟังซ้ำ)
  evaluate.py      CER
  vad.py           ffmpeg: 16 kHz mono, silencedetect, ตัด clip <= 28 วินาที
  engines/         base.py (run = load -> transcribe -> unload), typhoon_whisper, openthai, visai
tests/test_core.py 19 tests
examples/sample_segments_hyps.json   ผลจำลองของ 3 โมเดล ใช้ลอง combine ได้ทันที
```

ระดับสีในผลลัพธ์:
- green: 3/3 โมเดลตรงกัน
- yellow: 2/3 ตรงกัน ใช้เสียงข้างมาก
- red: ไม่มีเสียงข้างมาก ส่งให้ LLM ตัดสิน
- `needs_human = true`: LLM ตอบ 0, ตอบไม่ถูกรูปแบบ หรือ backend ล่ม ให้คนฟังซ้ำ

## 4. โมเดล 3 ตัว

| ลำดับ (ใช้ตัดสินเมื่อคะแนนเท่ากัน) | โมเดล | ขนาด | ไลเซนส์ | วิธีรัน | จุดแข็ง / จุดอ่อน |
| --- | --- | --- | --- | --- | --- |
| 1 | VISAI OpenSpeech (`VISAI-AI/visai-openspeech-offline-flash-preview`) | 337M | CC BY-SA 4.0 ต้องให้เครดิต "Powered by VISAI OpenSpeech" ในแอปหรือบริการ | ONNX ผ่าน inference server ของ VISAI รันได้ทั้ง CPU และ CUDA | ในเปเปอร์ index ดีที่สุดในกลุ่มโมเดลเปิด (13.48 โหมด Performance) แต่หน้าโมเดลพรีวิวรายงาน 15.61 / decoder วนซ้ำได้กับเสียงยาก ถ้าเจอให้ใช้โหมด flash (CTC ไม่วน) / เป็นรุ่นพรีวิว |
| 2 | OpenThai2.1 ASR Streaming (`iapp/OpenThai2.1-ASR-Streaming-20261202`) | 0.64B | OpenThai Community License 1.0 ใช้เชิงพาณิชย์ฟรีถ้าองค์กรมีรายได้ <= 10 ล้าน USD/ปี | NeMo (`nemo-toolkit[asr]==3.0.0`), ไฟล์ .nemo 2.56 GB, ใช้ GPU ราว 6.6 GB ต่อ process | FLEURS 8.23 vs Typhoon 11.28 / แพ้ Typhoon บน TVSpeech / ไฟล์ยาวต้องตัดตามช่วงเงียบก่อน / ไม่มี custom vocabulary |
| 3 | Typhoon Whisper Large V3 (`typhoon-ai/typhoon-whisper-large-v3`) | 1.55B | ดูบนหน้าโมเดล | transformers pipeline, fp16 บน GPU | สถาปัตยกรรมต่างจากสองตัวแรก ทำให้ผิดคนละที่ เหมาะกับการโหวต / อ่อนมากกับไมค์ไกล |

ตัวสำรองที่ใช้ RAM น้อย: `iapp/OpenThai2.1-ASR-Edge-20261205` (33M, รันบน CPU ผ่าน ONNX, ใช้ราว 0.5 GB)
ตัวสำรองสำหรับคำเฉพาะ: Typhoon ASR Streaming ปรับให้เอนไปทางคำในรายการวลีหรือ n-gram ตอนถอดได้ (ใช้กับ glossary ของงาน)

**ต้องรันทีละโมเดล** (`Engine.run()` load → ถอดทุก clip → unload) เพราะ VRAM มีแค่ 8 GB

## 5. ลำดับงานสำหรับ Claude Code

> กฎจากผู้ใช้: ก่อนติดตั้งแพ็กเกจ ดาวน์โหลดโมเดล หรือเปลี่ยนการตั้งค่าระบบ ต้องเสนอแผนและรอให้ผู้ใช้อนุมัติก่อนทุกครั้ง
> ถ้าเจอ error ให้หยุด รายงานข้อเท็จจริง และไม่แก้เอง

1. **ตั้งสภาพแวดล้อม:** สร้าง venv (Python 3.12) → `pip install -r requirements.txt` → `python -m pytest -q`
   ผ่านเมื่อได้ 19 passed และมี `ffmpeg` อยู่ใน PATH
2. **ลอง combine กับข้อมูลจำลอง:** `python -m thai_asr_ensemble combine examples/sample_segments_hyps.json --out out_demo --claude-export`
   ผ่านเมื่อเปิด `out_demo/transcript.docx` แล้วเห็นไฮไลต์และตารางรายการต้องฟังซ้ำ 1 รายการ
3. **Typhoon Whisper:** ติดตั้ง torch แบบ CUDA และ transformers → `prepare` ไฟล์เสียงทดสอบสั้นๆ → `transcribe WORK --engines typhoon`
   จดเวลาที่ใช้และ VRAM สูงสุด (ดูจาก `nvidia-smi`)
4. **OpenThai2.1:** ติดตั้ง `nemo-toolkit[asr]==3.0.0` → เปิดตัวอย่าง Python บน model card แล้วแก้ `engines/openthai.py` ให้ตรง (ชื่อ argument ของ `target_lang`, รูปแบบผลลัพธ์)
   ถ้าติดตั้ง NeMo บน Windows ไม่ผ่าน ให้รายงานผู้ใช้ แล้วเสนอทางเลือก 2 ทาง: รันใน WSL2 หรือเปลี่ยนไปใช้รุ่น Edge (ONNX บน CPU)
5. **VISAI:** clone `visai-ai/visai-openspeech-inference-server` → รันตาม README → แก้ `engines/visai.py` (endpoint, ชื่อ field ใน request และ response, โหมด `performance`)
   - เพิ่มตัวป้องกันการวนซ้ำ: ถ้าผลลัพธ์มีท่อนยาวตั้งแต่ 4 พยางค์ขึ้นไปซ้ำกันตั้งแต่ 3 ครั้ง ให้ถอด clip นั้นใหม่ด้วยโหมด `flash`
6. **รันจริงครบทุกขั้น:** `python -m thai_asr_ensemble run AUDIO --out OUT --llm-url http://localhost:1234/v1 --llm-model <ชื่อโมเดล Qwen ใน LM Studio>`
   ใช้ temperature 0 ตามค่าที่ตั้งไว้ในโค้ด
7. **ชุดเฉลยและเกณฑ์ผ่าน (สำคัญที่สุด):**
   - ผู้ใช้อัดเสียงตัวเองหรือใช้เสียงที่ได้รับอนุญาต รวม 30 นาที แล้วแก้บทถอดเองให้ถูก 100% → `gold/ref.txt`
   - export ข้อความของแต่ละ engine และของระบบรวม แล้วรัน `python -m thai_asr_ensemble eval gold/ref.txt visai=... openthai=... typhoon=... ensemble=...`
   - **เกณฑ์ผ่าน:** CER ของระบบรวมต้องต่ำกว่าโมเดลเดี่ยวที่ดีที่สุด ถ้าไม่ต่ำกว่า ให้ลองปรับ `--weights` หรือปิด LLM แล้ววัดใหม่ บันทึกผลทุกครั้งใน `RESULTS.md`
8. **ให้ Claude Code เป็นผู้ตัดสินแทน LLM ในเครื่อง:** รัน `combine ... --claude-export` → Claude Code อ่าน `claude_decisions.json` แล้วใส่ `choice` เป็นตัวเลขเท่านั้น (0 = ไม่แน่ใจ ห้ามแต่งข้อความใหม่) → `apply-decisions OUT/transcript.json OUT/claude_decisions.json --out OUT`
   ทางนี้ส่งข้อความบางช่วงขึ้นคลาวด์ ห้ามใช้กับไฟล์ที่เป็นความลับถ้ายังไม่ได้รับความยินยอม

## 6. กฎของระบบ

- LLM ห้ามแต่งข้อความเอง เลือกได้จากตัวเลือกเท่านั้น (มีงานวิจัยที่ให้ LLM แก้ผลถอดเสียงจากผลลัพธ์เดียวแล้วคำผิดกลับเพิ่มขึ้น)
- LLM ฟังเสียงไม่ได้ ถ้าตัวเลือกทุกตัวผิด คนต้องฟังเอง
- ไฟล์เสียงและบทถอดที่เป็นความลับอยู่บนเครื่องเท่านั้น ห้าม commit ไฟล์เสียงหรือบทถอดเข้า git (เพิ่ม `*.wav *.mp3 *.m4a out*/ work/ gold/` ใน .gitignore)
- ถ้าโมเดลทั้ง 3 ตัวผิดเหมือนกัน การโหวตจับไม่ได้ วิธีเดียวคือใช้ glossary และให้คนตรวจ

## 7. ข้อจำกัดและงานต่อ (TODO)

- timestamp ยังละเอียดแค่ระดับ segment (ช่วงละไม่เกิน 28 วินาที) ถ้าจะให้ละเอียดระดับคำ ให้ใช้ token timestamps ของ VISAI หรือทำ forced alignment
- การแยกผู้พูดมักรวมคำถามสั้นๆ ของคนอื่นไว้กับผู้พูดหลัก แก้ทีละช่วงได้ในหน้าเว็บ
- glossary ตอนนี้ใช้แค่ใน prompt ของ LLM ควรเพิ่มการเช็กคำใน glossary ที่สะกดเพี้ยนไปเล็กน้อยแล้วไฮไลต์ให้ตรวจ
- `display.py` แปลงเฉพาะจำนวนเต็มที่ตั้งแต่ 10 ขึ้นไปเป็นเลขอารบิก ยังไม่รองรับทศนิยมและหน่วยเงิน
- เว้นวรรคระหว่างวลีภาษาไทยในผลลัพธ์หายไป (ตอนโหวตตัดช่องว่างทิ้ง) ควรดึงตำแหน่งวรรคจากโมเดลลำดับ 1 กลับมาใส่
- ทุกโมเดลอ่อนมากกับไมค์ไกล การอัดเสียงใกล้ปากช่วยได้มากกว่าการเปลี่ยนโมเดล
- ไฟล์สั้นกว่าราว 1–2 วินาทีอาจได้ผลว่าง `vad.plan_segments` จึงรวมช่วงสั้นเข้าด้วยกันไว้แล้ว

## 8. แหล่งที่มา

- VISAI OpenSpeech paper: https://arxiv.org/pdf/2611.41102
- VISAI model card: https://huggingface.co/VISAI-AI/visai-openspeech-offline-flash-preview
- VISAI collection: https://huggingface.co/collections/VISAI-AI/visai-open-speech
- OpenThai2.1 ASR Streaming: https://huggingface.co/iapp/OpenThai2.1-ASR-Streaming-20261202
- OpenThai2.1 ASR Edge: https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205
- Typhoon Whisper Large V3: https://huggingface.co/typhoon-ai/typhoon-whisper-large-v3
- Typhoon ASR Streaming (biasing): https://arxiv.org/pdf/2609.14991
- ROVER (NIST): https://www.nist.gov/node/643126
- ROVER hybrid + E2E, ~14% WERR: https://aclanthology.org/2024.lrec-main.547.pdf
- LLM ASR correction survey (1-best prompting can raise WER): https://arxiv.org/pdf/2508.07285
