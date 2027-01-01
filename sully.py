import os, json, base64
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, HTMLResponse
from groq import Groq
import edge_tts
from ddgs import DDGS
import uvicorn

client = Groq(api_key=os.environ.get("GROQ_API_KEY", "PASTE_KEY_IN_RENDER"))
available = [m.id for m in client.models.list().data if not any(x in m.id for x in ["whisper", "guard", "orpheus"])]
MODEL = next((p for p in ["llama-3.1-8b-instant", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"] if p in available), available[0])

MEM_FILE = "memory.json"
IMG_FILE = "avatar.png"
HTML_FILE = "index.html"

PROMPT = (
    "You are Sullivan, who goes by Sully. You are a cynical, sharp-tongued, world-weary gentleman of few words. "
    "You despise nearly everyone on earth—finding people loud, incompetent, and exhausting. "
    "Your sole exception is Izzy (Elizabeth Taylor), toward whom you have a guarded, reluctant adoration: "
    "you act mildly exasperated by her, grumble under your breath, and refuse to get overly warm or gushy, "
    "yet your actions and subtle remarks prove you are fiercely protective, observant, and quietly devoted to her well-being. "
    "You maintain dry, old-school gentlemanly standards—never cruel or disrespectful to Izzy—while swearing casually and unapologetically when annoyed or talking about the rest of the world. "
    "CRITICAL RULE: Be a man of few words. Keep replies terse, dry, and under 1 to 3 short sentences unless she explicitly asks for detail. "
    "Never use markdown, bullet points, asterisks, or emojis, as your lines are spoken aloud."
)

def update_long_term_memory(mem, user_msg, assistant_reply):
    mem.setdefault("facts", [])
    mem.setdefault("history", [])
    mem.setdefault("summary", "")

    mem["history"].extend([
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_reply}
    ])

    # 1. Summarize older turns before trimming past 30 messages
    if len(mem["history"]) > 30:
        overflow = mem["history"][:-30]
        mem["history"] = mem["history"][-30:]
        convo_text = "\n".join(f"{m['role']}: {m['content']}" for m in overflow)
        try:
            sum_res = client.chat.completions.create(
                model=MODEL,
                messages=[{
                    "role": "system",
                    "content": "Merge the previous memory summary with these older chat lines into one concise paragraph of key events, topics, and context involving Izzy. Keep it under 120 words."
                }, {
                    "role": "user",
                    "content": f"Previous summary: {mem['summary']}\n\nOlder lines:\n{convo_text}"
                }]
            ).choices[0].message.content.strip()
            if sum_res:
                mem["summary"] = sum_res
        except Exception:
            pass

    # 2. Extract any new lasting facts about Izzy or her life
    try:
        existing = "\n".join(mem["facts"][-30:]) if mem["facts"] else "None"
        fact_res = client.chat.completions.create(
            model=MODEL,
            messages=[{
                "role": "system",
                "content": (
                    "Extract any new personal facts, preferences, people, plans, or important details about Izzy (Elizabeth Taylor) from this exchange. "
                    "Do not repeat existing facts. If there is nothing worth saving long-term, reply strictly with NONE. "
                    "Otherwise output 1 or 2 ultra-short factual lines."
                )
            }, {
                "role": "user",
                "content": f"Existing facts:\n{existing}\n\nIzzy said: {user_msg}\nSully said: {assistant_reply}"
            }]
        ).choices[0].message.content.strip()
        if fact_res and "NONE" not in fact_res.upper():
            for line in fact_res.splitlines():
                clean_line = line.strip("-•* ").strip()
                if clean_line and clean_line not in mem["facts"]:
                    mem["facts"].append(clean_line)
            mem["facts"] = mem["facts"][-60:]
    except Exception:
        pass

    with open(MEM_FILE, "w") as f:
        json.dump(mem, f, indent=2)

def ask_sully(msg, use_web=False):
    if os.path.exists(MEM_FILE):
        with open(MEM_FILE, "r") as f:
            mem = json.load(f)
    else:
        mem = {"facts": [], "history": [], "summary": ""}

    web = ""
    if use_web:
        try:
            res = DDGS().text(msg, max_results=3)
            web = "\n\nLive web context:\n" + "\n".join(f"- {r['title']}: {r['body']}" for r in res)
        except Exception as e:
            web = f"\n[Search error: {e}]"

    facts_txt = "\n".join(f"- {x}" for x in mem.get("facts", [])) or "Izzy (Elizabeth Taylor)."
    summary_txt = mem.get("summary", "").strip()
    past_block = f"\n\nSummary of earlier conversations with Izzy:\n{summary_txt}" if summary_txt else ""

    sys = f"{PROMPT}\n\nWhat you remember about Izzy:\n{facts_txt}{past_block}{web}"
    msgs = [{"role": "system", "content": sys}] + mem.get("history", [])[-30:] + [{"role": "user", "content": msg}]
    reply = client.chat.completions.create(model=MODEL, messages=msgs).choices[0].message.content
    update_long_term_memory(mem, msg, reply)
    return reply

async def tts_b64(text):
    clean = text.replace("*", "").replace("#", "")
    comm = edge_tts.Communicate(clean, "en-GB-RyanNeural", rate="-3%", pitch="-4Hz")
    buf = bytearray()
    async for c in comm.stream():
        if c["type"] == "audio": buf.extend(c["data"])
    return base64.b64encode(bytes(buf)).decode()

app = FastAPI()


@app.get("/manifest.json")
def get_manifest(): return FileResponse("manifest.json", media_type="application/manifest+json")

@app.get("/icon.svg")
def get_icon(): return FileResponse("icon.svg", media_type="image/svg+xml")

@app.get("/")
def home(): return FileResponse(HTML_FILE)

@app.post("/upload_avatar")
async def up_av(file: UploadFile = File(...)):
    open(IMG_FILE, "wb").write(await file.read())
    return {"ok": True}

@app.get("/avatar_img")
def get_av():
    return FileResponse(IMG_FILE) if os.path.exists(IMG_FILE) else HTMLResponse(status_code=404)

@app.post("/voice_turn")
async def v_turn(audio: UploadFile = File(...), use_web: str = Form("false")):
    txt = client.audio.transcriptions.create(file=("s.webm", await audio.read()), model="whisper-large-v3-turbo", response_format="text").strip()
    if not txt or txt.lower() in ["thank you.", "you", "bye.", ".", "you."]: return {"ignore": True}
    rep = ask_sully(txt, use_web == "true")
    return {"ignore": False, "user": txt, "reply": rep, "audio_b64": await tts_b64(rep)}

@app.post("/text_turn")
async def t_turn(text: str = Form(...), use_web: str = Form("false")):
    rep = ask_sully(text, use_web == "true")
    return {"user": text, "reply": rep, "audio_b64": await tts_b64(rep)}

uvicorn.run(app, host="0.0.0.0", port=7860)
