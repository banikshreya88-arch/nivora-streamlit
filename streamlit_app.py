import asyncio
import base64
import concurrent.futures
import io
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import edge_tts
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types

# ==========================================================
# 1. PAGE CONFIG & RESPONSIVE FULL-SCREEN STYLING
# ==========================================================
st.set_page_config(
    page_title="NIVORA — AI Companion",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 1rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        max-width: 100% !important;
      }
      iframe {
        border-radius: 18px !important;
        width: 100% !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

DB_PATH = "nivora_memory.db"
LOGO_PATH = Path("assets/nivora_logo.png")
BOY_IMG_PATH = Path("assets/boy_companion.jpg")
GIRL_IMG_PATH = Path("assets/girl_companion.jpg")

CHAT_FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.0-flash",
    "gemini-2.5-flash",
]
IMAGE_FALLBACK_MODELS = [
    "gemini-3.1-flash-image",
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-lite-image",
    "gemini-2.5-flash-image",
]

# ==========================================================
# 2. DATABASE (Users, Conversations, Messages, Memories)
# ==========================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            character_gender TEXT NOT NULL,
            voice_enabled INTEGER DEFAULT 1,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            title TEXT,
            updated_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT,
            role TEXT,
            content TEXT,
            image_b64 TEXT,
            blackboard_json TEXT,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            category TEXT,
            content TEXT,
            importance INTEGER DEFAULT 3,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


init_db()


def db_get_user():
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT id, name, character_gender, voice_enabled FROM users LIMIT 1").fetchone()
    conn.close()
    if row:
        return {"id": row[0], "name": row[1], "character_gender": row[2], "voice_enabled": bool(row[3])}
    return None


def db_save_user(name: str, gender: str):
    conn = sqlite3.connect(DB_PATH)
    uid = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("DELETE FROM users")
    conn.execute(
        "INSERT INTO users (id, name, character_gender, voice_enabled, created_at) VALUES (?, ?, ?, 1, ?)",
        (uid, name.strip(), gender, now),
    )
    conn.execute(
        "INSERT INTO memories (id, user_id, category, content, importance, created_at) VALUES (?, ?, 'fact', ?, 5, ?)",
        (str(uuid.uuid4()), uid, f"The user's name is {name.strip()}.", now),
    )
    conn.commit()
    conn.close()
    return db_get_user()


def db_list_memories(user_id: str):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, category, content, importance FROM memories WHERE user_id = ? ORDER BY importance DESC, created_at DESC",
        (user_id,),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "category": r[1], "content": r[2], "importance": r[3]} for r in rows]


def db_add_memory(user_id: str, category: str, content: str, importance: int = 4):
    conn = sqlite3.connect(DB_PATH)
    existing = conn.execute(
        "SELECT 1 FROM memories WHERE user_id = ? AND lower(content) = ?",
        (user_id, content.lower().strip()),
    ).fetchone()
    if not existing:
        conn.execute(
            "INSERT INTO memories (id, user_id, category, content, importance, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), user_id, category, content.strip(), importance, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    conn.close()


def db_delete_memory(mem_id: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
    conn.commit()
    conn.close()


def db_list_conversations(user_id: str):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, title, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
        (user_id,),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "updated_at": r[2]} for r in rows]


def db_get_messages(conv_id: str):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT role, content, image_b64, blackboard_json FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
        (conv_id,),
    ).fetchall()
    conn.close()
    return [
        {
            "role": r[0],
            "content": r[1],
            "image_b64": r[2],
            "blackboard": json.loads(r[3]) if r[3] else None,
        }
        for r in rows
    ]


def db_save_message(
    conv_id: str,
    user_id: str,
    title_hint: str,
    role: str,
    content: str,
    image_b64: str | None = None,
    blackboard: dict | None = None,
):
    conn = sqlite3.connect(DB_PATH)
    now = datetime.now(timezone.utc).isoformat()
    exists = conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if not exists:
        conn.execute(
            "INSERT INTO conversations (id, user_id, title, updated_at) VALUES (?, ?, ?, ?)",
            (conv_id, user_id, title_hint[:45], now),
        )
    else:
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
    conn.execute(
        "INSERT INTO messages (id, conversation_id, role, content, image_b64, blackboard_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (str(uuid.uuid4()), conv_id, role, content, image_b64, json.dumps(blackboard) if blackboard else None, now),
    )
    conn.commit()
    conn.close()


# ==========================================================
# 3. GEMINI MULTI-KEY FAILOVER + AUTO MODEL SWITCHING
# ==========================================================
def get_api_keys() -> list[str]:
    raw = ""
    try:
        raw = st.secrets.get("GEMINI_API_KEYS", "") or st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    if not raw:
        raw = os.environ.get("GEMINI_API_KEYS", "") or os.environ.get("GEMINI_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def call_gemini_auto(contents, config=None, is_image=False):
    keys = get_api_keys()
    if not keys:
        raise RuntimeError("GEMINI_API_KEYS not found! Add it in Streamlit Secrets.")

    cache_key = "img" if is_image else "chat"
    working = st.session_state.setdefault("_working_models", {})
    candidates = []
    if cache_key in working:
        candidates.append(working[cache_key])
    for m in (IMAGE_FALLBACK_MODELS if is_image else CHAT_FALLBACK_MODELS):
        if m not in candidates:
            candidates.append(m)

    last_err = None
    for key in keys:
        client = genai.Client(api_key=key)
        queue = list(candidates)
        tried = set()
        discovered = False

        while queue:
            model = queue.pop(0)
            if model in tried:
                continue
            tried.add(model)
            try:
                kwargs = {"model": model, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                resp = client.models.generate_content(**kwargs)
                working[cache_key] = model
                return resp
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                err_lower = err_str.lower()
                if any(t in err_lower for t in ["404", "not_found", "no longer available", "deprecated", "429", "resource_exhausted", "quota", "500", "503", "unavailable", "overloaded", "internal"]):
                    rec = re.search(r"models/([a-zA-Z0-9._-]+)", err_str)
                    if rec and rec.group(1) not in tried:
                        queue.insert(0, rec.group(1))
                    elif not queue and not discovered:
                        discovered = True
                        try:
                            for m_obj in client.models.list():
                                name = (getattr(m_obj, "name", "") or "").replace("models/", "")
                                if is_image and ("image" in name or "banana" in name):
                                    queue.append(name)
                                elif not is_image and "gemini" in name and "image" not in name and "embedding" not in name:
                                    queue.append(name)
                        except Exception:
                            pass
                    continue
                break
    raise last_err or RuntimeError("Gemini call failed.")


async def _tts_async(text: str, gender: str) -> bytes:
    clean = re.sub(r"[*_`#>\[\]]", "", text).strip() or "Ready."
    voice = "en-US-AndrewNeural" if gender == "boy" else "en-US-AvaNeural"
    comm = edge_tts.Communicate(clean, voice=voice)
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


def generate_voice_bytes(text: str, gender: str) -> bytes | None:
    try:
        return asyncio.run(_tts_async(text, gender))
    except RuntimeError:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, _tts_async(text, gender)).result(timeout=15)
    except Exception:
        return None


# ==========================================================
# 4. FULL-SCREEN RESPONSIVE CHARACTER STAGE WITH REAL-TIME LIP-SYNC
# ==========================================================
@st.cache_data
def load_b64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("utf-8")


def render_character_stage(
    gender: str,
    audio_bytes: bytes | None = None,
    phone_img_b64: str | None = None,
):
    img_path = str(GIRL_IMG_PATH if gender == "girl" else BOY_IMG_PATH)
    char_b64 = load_b64(img_path)
    if not char_b64:
        st.warning("Character image not found in assets/.")
        return

    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8") if audio_bytes else ""
    phone_js = json.dumps(f"data:image/png;base64,{phone_img_b64}") if phone_img_b64 else "null"

    # Exact mouth & virtual-phone coordinates on the original character images
    if gender == "girl":
        mouth_x, mouth_y, mouth_w = 0.540, 0.348, 0.042
        eye_l = {"x": 0.514, "y": 0.287, "r": 0.017}
        eye_r = {"x": 0.562, "y": 0.295, "r": 0.017}
        phone_rect = {"x": 0.088, "y": 0.402, "w": 0.105, "h": 0.185}
    else:
        mouth_x, mouth_y, mouth_w = 0.486, 0.286, 0.040
        eye_l = {"x": 0.453, "y": 0.228, "r": 0.016}
        eye_r = {"x": 0.496, "y": 0.236, "r": 0.016}
        phone_rect = {"x": 0.795, "y": 0.375, "w": 0.095, "h": 0.165}

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta name="viewport" content="width=device-width, initial-scale=1.0" />
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
          width: 100%;
          height: 100%;
          overflow: hidden;
          background: radial-gradient(circle at 50% 35%, #161538 0%, #070614 100%);
          font-family: system-ui, -apple-system, sans-serif;
        }}
        .stage {{
          position: relative;
          width: 100%;
          height: 100%;
          display: flex;
          align-items: center;
          justify-content: center;
        }}
        canvas {{
          width: 100%;
          height: 100%;
          display: block;
        }}
        .controls {{
          position: absolute;
          bottom: 12px;
          right: 12px;
          display: flex;
          gap: 8px;
          z-index: 10;
        }}
        .btn {{
          background: rgba(15, 23, 42, 0.82);
          color: #38bdf8;
          border: 1px solid rgba(56, 189, 248, 0.45);
          padding: 8px 14px;
          border-radius: 999px;
          font-size: 13px;
          font-weight: 600;
          cursor: pointer;
          backdrop-filter: blur(8px);
        }}
        .btn:hover {{
          background: rgba(56, 189, 248, 0.2);
        }}
      </style>
    </head>
    <body>
      <div class="stage">
        <canvas id="charCanvas"></canvas>
        <div class="controls">
          <button id="playBtn" class="btn" style="display:none;">🔊 Play Voice</button>
        </div>
      </div>

      <script>
        const canvas = document.getElementById("charCanvas");
        const ctx = canvas.getContext("2d");
        const playBtn = document.getElementById("playBtn");

        const charImg = new Image();
        charImg.src = "data:image/jpeg;base64,{char_b64}";

        const phoneImgSrc = {phone_js};
        let phoneImg = null;
        if (phoneImgSrc) {{
          phoneImg = new Image();
          phoneImg.src = phoneImgSrc;
        }}

        const mouthCfg = {{ x: {mouth_x}, y: {mouth_y}, w: {mouth_w} }};
        const eyeL = {json.dumps(eye_l)};
        const eyeR = {json.dumps(eye_r)};
        const phoneCfg = {json.dumps(phone_rect)};

        let mouthOpen = 0;
        let analyser = null;
        let dataArray = null;
        let audioCtx = null;
        let audioEl = null;
        let isSpeaking = false;

        function setupAudio(b64) {{
          if (!b64) return;
          playBtn.style.display = "inline-block";
          audioEl = new Audio("data:audio/mp3;base64," + b64);
          audioEl.crossOrigin = "anonymous";

          const initAnalyser = () => {{
            if (!audioCtx) {{
              const AC = window.AudioContext || window.webkitAudioContext;
              audioCtx = new AC();
              const src = audioCtx.createMediaElementSource(audioEl);
              analyser = audioCtx.createAnalyser();
              analyser.fftSize = 256;
              dataArray = new Uint8Array(analyser.frequencyBinCount);
              src.connect(analyser);
              analyser.connect(audioCtx.destination);
            }}
            if (audioCtx.state === "suspended") audioCtx.resume();
          }};

          const startPlay = () => {{
            initAnalyser();
            audioEl.currentTime = 0;
            audioEl.play().then(() => {{
              isSpeaking = true;
              playBtn.textContent = "🔊 Speaking...";
            }}).catch(() => {{
              playBtn.textContent = "🔊 Tap to Hear Voice";
            }});
          }};

          audioEl.onended = () => {{
            isSpeaking = false;
            mouthOpen = 0;
            playBtn.textContent = "🔊 Replay Voice";
          }};

          playBtn.onclick = startPlay;
          startPlay();
        }}

        function resizeCanvas() {{
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          canvas.width = canvas.clientWidth * dpr;
          canvas.height = canvas.clientHeight * dpr;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        window.addEventListener("resize", resizeCanvas);
        resizeCanvas();

        const startTime = performance.now();
        function draw(now) {{
          requestAnimationFrame(draw);
          if (!charImg.complete) return;

          const cw = canvas.clientWidth;
          const ch = canvas.clientHeight;
          ctx.clearRect(0, 0, cw, ch);

          // Exact "contain" fit so the image NEVER crops on PC, laptop, or phone
          const scale = Math.min(cw / charImg.width, ch / charImg.height);
          const drawW = charImg.width * scale;
          const drawH = charImg.height * scale;
          const offsetX = (cw - drawW) / 2;
          const offsetY = (ch - drawH) / 2;

          // Lifelike breathing, gentle body/head sway & blinking
          const t = (now - startTime) / 1000;
          const breath = Math.sin(t * 2.1) * 1.8;
          const swayX = Math.sin(t * 0.85) * 1.4;
          const tilt = Math.sin(t * 0.7) * 0.0055;

          ctx.save();
          ctx.translate(offsetX + drawW / 2 + swayX, offsetY + drawH / 2 + breath);
          ctx.rotate(tilt);
          ctx.drawImage(charImg, -drawW / 2, -drawH / 2, drawW, drawH);
          ctx.restore();

          // Natural Eye Blinking every ~3.4 seconds
          const blinkCycle = t % 3.4;
          if (blinkCycle > 3.22) {{
            const blinkAmount = Math.sin(((blinkCycle - 3.22) / 0.18) * Math.PI);
            [eyeL, eyeR].forEach((eye) => {{
              const ex = offsetX + swayX + eye.x * drawW;
              const ey = offsetY + breath + eye.y * drawH;
              const er = eye.r * drawW;
              ctx.save();
              ctx.fillStyle = "rgba(242, 200, 182, " + (0.85 * blinkAmount) + ")";
              ctx.beginPath();
              ctx.ellipse(ex, ey, er * 1.15, Math.max(1.5, er * 0.75 * blinkAmount), 0, 0, Math.PI * 2);
              ctx.fill();
              ctx.strokeStyle = "rgba(65, 38, 32, " + (0.75 * blinkAmount) + ")";
              ctx.lineWidth = 1.4;
              ctx.beginPath();
              ctx.moveTo(ex - er, ey);
              ctx.quadraticCurveTo(ex, ey + er * 0.35 * blinkAmount, ex + er, ey);
              ctx.stroke();
              ctx.restore();
            }});
          }}

          // Draw uploaded/edited image on the Virtual Smartphone screen if present
          if (phoneImg && phoneImg.complete) {{
            const px = offsetX + phoneCfg.x * drawW;
            const py = offsetY + breath + phoneCfg.y * drawH;
            const pw = phoneCfg.w * drawW;
            const ph = phoneCfg.h * drawH;
            ctx.save();
            ctx.beginPath();
            ctx.roundRect(px, py, pw, ph, 6);
            ctx.clip();
            ctx.drawImage(phoneImg, px, py, pw, ph);
            ctx.restore();
          }}

          // Measure real-time voice amplitude for Lip-Sync
          let targetMouth = 0;
          if (isSpeaking && analyser && dataArray) {{
            analyser.getByteFrequencyData(dataArray);
            let sum = 0;
            for (let i = 2; i < 32; i++) sum += dataArray[i];
            const avg = sum / 30;
            targetMouth = Math.min(1, Math.max(0, (avg - 12) / 90));
          }}
          mouthOpen += (targetMouth - mouthOpen) * 0.42;

          // Animate exact character mouth & subtle jaw movement when speaking
          if (mouthOpen > 0.04) {{
            const mx = offsetX + mouthCfg.x * drawW;
            const my = offsetY + breath + mouthCfg.y * drawH;
            const mw = mouthCfg.w * drawW;
            const mh = Math.max(2, mouthOpen * mw * 0.55);

            // Subtle lower-chin drop from the original image
            const jawShift = mouthOpen * 3.5;
            ctx.save();
            ctx.beginPath();
            ctx.ellipse(mx, my + mh * 0.8 + jawShift * 0.5, mw * 0.68, mw * 0.45, 0, 0, Math.PI);
            ctx.clip();
            ctx.drawImage(charImg, offsetX, offsetY + breath + jawShift, drawW, drawH);
            ctx.restore();

            // Natural shaded inner mouth opening
            ctx.save();
            ctx.fillStyle = `rgba(72, 18, 28, ${{0.65 + mouthOpen * 0.3}})`;
            ctx.beginPath();
            ctx.ellipse(mx, my + mh * 0.2, mw * 0.42, mh * 0.5, 0, 0, Math.PI * 2);
            ctx.fill();

            ctx.strokeStyle = "rgba(225, 145, 138, 0.55)";
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.ellipse(mx, my + mh * 0.25, mw * 0.45, mh * 0.55, 0, 0.15, Math.PI - 0.15);
            ctx.stroke();
            ctx.restore();
          }}
        }}

        charImg.onload = () => {{
          resizeCanvas();
          setupAudio("{audio_b64}");
        }};
        requestAnimationFrame(draw);
      </script>
    </body>
    </html>
    """
    components.html(html, height=470)


# ==========================================================
# 5. WELCOME / REGISTRATION SCREEN
# ==========================================================
user = db_get_user()

if user is None:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=110)
        st.title("Welcome to NIVORA")
        st.caption("Let's get to know you!")
        name_input = st.text_input("What is your name?", placeholder="Enter your name...")
        c_boy, c_girl = st.columns(2)
        with c_boy:
            if BOY_IMG_PATH.exists():
                st.image(str(BOY_IMG_PATH), use_container_width=True)
        with c_girl:
            if GIRL_IMG_PATH.exists():
                st.image(str(GIRL_IMG_PATH), use_container_width=True)

        gender_choice = st.radio(
            "Choose Your AI Character:",
            ["Boy (Male Voice)", "Girl (Female Voice)"],
            horizontal=True,
        )
        if st.button("Continue →", type="primary", use_container_width=True):
            if not name_input.strip():
                st.warning("Please enter your name to continue.")
            else:
                g = "boy" if gender_choice.startswith("Boy") else "girl"
                db_save_user(name_input, g)
                st.rerun()
    st.stop()

# ==========================================================
# 6. SIDEBAR (New Chat, History, Memories, Profile, Settings)
# ==========================================================
if "conv_id" not in st.session_state:
    st.session_state.conv_id = str(uuid.uuid4())
if "study_mode" not in st.session_state:
    st.session_state.study_mode = False

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=64)
    st.subheader(f"Hi, {user['name']}!")
    st.caption(f"NIVORA ({user['character_gender'].title()})")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.conv_id = str(uuid.uuid4())
        st.session_state["last_audio"] = None
        st.rerun()

    st.session_state.study_mode = st.toggle("🎓 Study Mode", value=st.session_state.study_mode)

    st.divider()
    st.markdown("**💬 Chat History**")
    for conv in db_list_conversations(user["id"]):
        if st.button(conv["title"], key=f"conv_{conv['id']}", use_container_width=True):
            st.session_state.conv_id = conv["id"]
            st.session_state["last_audio"] = None
            st.rerun()

    st.divider()
    with st.expander("🧠 Saved Memories"):
        mems = db_list_memories(user["id"])
        for m in mems:
            c1, c2 = st.columns([4, 1])
            c1.write(f"• {m['content']}")
            if c2.button("🗑️", key=f"del_{m['id']}"):
                db_delete_memory(m["id"])
                st.rerun()

    with st.expander("⚙️ Switch Character"):
        new_g = st.radio(
            "Character",
            ["boy", "girl"],
            index=0 if user["character_gender"] == "boy" else 1,
            format_func=lambda x: "Boy (Male Voice)" if x == "boy" else "Girl (Female Voice)",
        )
        if st.button("Update Character"):
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE users SET character_gender = ? WHERE id = ?", (new_g, user["id"]))
            conn.commit()
            conn.close()
            st.rerun()

# ==========================================================
# 7. MAIN INTERFACE (Exact Full-Screen Character + Lip-Sync + Chat + Blackboard)
# ==========================================================
msgs = db_get_messages(st.session_state.conv_id)
last_img = next((m["image_b64"] for m in reversed(msgs) if m.get("image_b64")), None)
last_bb = next((m["blackboard"] for m in reversed(msgs) if m.get("blackboard")), None)

render_character_stage(
    user["character_gender"],
    audio_bytes=st.session_state.get("last_audio"),
    phone_img_b64=last_img,
)

if last_bb:
    with st.expander(f"🧑‍🏫 Interactive Blackboard: {last_bb.get('title', 'Lesson')}", expanded=True):
        st.info(last_bb.get("summary", ""))
        for eq in last_bb.get("equations", []):
            st.code(eq)
        for s in last_bb.get("steps", []):
            st.markdown(f"**Step {s.get('step_number')}: {s.get('heading')}** — {s.get('explanation')}")

for m in msgs:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("image_b64"):
            st.image(base64.b64decode(m["image_b64"]), width=260)

uploaded = st.file_uploader("Upload Image (Vision / Edit)", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
prompt = st.chat_input("Ask Anything...")

if prompt:
    img_bytes = uploaded.read() if uploaded else None
    img_b64 = base64.b64encode(img_bytes).decode() if img_bytes else None

    db_save_message(st.session_state.conv_id, user["id"], prompt, "user", prompt, image_b64=img_b64)

    mems = db_list_memories(user["id"])
    mem_text = "\n".join(f"- {m['content']}" for m in mems[:10])
    trigger_bb = st.session_state.study_mode or ("don't understand" in prompt.lower()) or ("blackboard" in prompt.lower())

    bb_hint = (
        'Explain step-by-step. If the user is confused, append <BLACKBOARD_JSON>{"title":"...","summary":"...","equations":[],"steps":[{"step_number":1,"heading":"...","explanation":"..."}]}</BLACKBOARD_JSON> at the end.'
        if trigger_bb
        else ""
    )
    sys_prompt = f"""You are NIVORA, a warm, intelligent 3D AI Companion talking to {user['name']}.
Long-term memories about {user['name']}:
{mem_text}
{bb_hint}"""

    with st.spinner("NIVORA is thinking..."):
        try:
            parts = [types.Part.from_text(text=prompt)]
            if img_bytes:
                parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

            is_edit = bool(img_bytes and any(k in prompt.lower() for k in ["edit", "background", "remove", "add", "enhance", "restore"]))
            is_gen = bool(not img_bytes and any(k in prompt.lower() for k in ["generate an image", "create a picture", "make an image", "draw a picture"]))

            out_img_b64 = None
            bb_data = None
            if is_edit or is_gen:
                resp = call_gemini_auto(parts, config=types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"]), is_image=True)
                reply_text = f"{user['name']}, here is your image!"
                if resp.candidates:
                    for p_item in resp.candidates[0].content.parts:
                        if getattr(p_item, "inline_data", None) and p_item.inline_data.data:
                            out_img_b64 = base64.b64encode(p_item.inline_data.data).decode()
                        elif getattr(p_item, "text", None):
                            reply_text = p_item.text.strip()
            else:
                resp = call_gemini_auto(
                    [types.Content(role="user", parts=parts)],
                    config=types.GenerateContentConfig(system_instruction=sys_prompt, temperature=0.7),
                    is_image=False,
                )
                reply_text = (resp.text or "").strip()
                bb_match = re.search(r"<BLACKBOARD_JSON>\s*(.*?)\s*</BLACKBOARD_JSON>", reply_text, re.DOTALL)
                if bb_match:
                    try:
                        bb_data = json.loads(bb_match.group(1))
                    except Exception:
                        bb_data = None
                    reply_text = re.sub(r"<BLACKBOARD_JSON>.*?</BLACKBOARD_JSON>", "", reply_text, flags=re.DOTALL).strip()

            if any(k in prompt.lower() for k in ["favourite", "favorite", "my name", "i love", "i like", "my goal"]):
                db_add_memory(user["id"], "preference", prompt)

            db_save_message(st.session_state.conv_id, user["id"], prompt, "assistant", reply_text, image_b64=out_img_b64, blackboard=bb_data)
            audio = generate_voice_bytes(reply_text, user["character_gender"])
            st.session_state["last_audio"] = audio
        except Exception as chat_err:
            st.error(f"NIVORA could not reach Gemini right now: {chat_err}")
            st.stop()
    st.rerun()
