import asyncio
import base64
import concurrent.futures
import hashlib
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
# 1. PAGE CONFIG & FULL-SCREEN VOICE-FIRST STYLING
# ==========================================================
st.set_page_config(
    page_title="NIVORA — Voice AI Companion",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      #MainMenu, footer, header { visibility: hidden; height: 0; }
      .block-container {
        padding: 0.4rem 0.6rem 0.6rem 0.6rem !important;
        max-width: 100% !important;
      }
      iframe {
        border-radius: 16px !important;
        width: 100% !important;
      }
      /* Compact '+' uploader styling */
      [data-testid="stFileUploader"] section {
        padding: 0.25rem 0.5rem !important;
        min-height: 44px !important;
      }
      [data-testid="stFileUploader"] section > div {
        display: none;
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

VOICE_MAP = {
    "en": ("en-US-AndrewNeural", "en-US-AvaNeural"),
    "bn": ("bn-IN-BashkarNeural", "bn-IN-TanishaaNeural"),
    "hi": ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural"),
    "ta": ("ta-IN-ValluvarNeural", "ta-IN-PallaviNeural"),
    "te": ("te-IN-MohanNeural", "te-IN-ShrutiNeural"),
    "mr": ("mr-IN-ManoharNeural", "mr-IN-AarohiNeural"),
    "gu": ("gu-IN-NiranjanNeural", "gu-IN-DhwaniNeural"),
    "kn": ("kn-IN-GaganNeural", "kn-IN-SapnaNeural"),
    "ml": ("ml-IN-MidhunNeural", "ml-IN-SobhanaNeural"),
}

# ==========================================================
# 2. DATABASE (Users & Long-Term Memory)
# ==========================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            character_gender TEXT NOT NULL,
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
    row = conn.execute("SELECT id, name, character_gender FROM users LIMIT 1").fetchone()
    conn.close()
    if row:
        return {"id": row[0], "name": row[1], "character_gender": row[2]}
    return None


def db_save_user(name: str, gender: str):
    conn = sqlite3.connect(DB_PATH)
    uid = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("DELETE FROM users")
    conn.execute(
        "INSERT INTO users (id, name, character_gender, created_at) VALUES (?, ?, ?, ?)",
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
        "SELECT id, category, content FROM memories WHERE user_id = ? ORDER BY importance DESC, created_at DESC",
        (user_id,),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "category": r[1], "content": r[2]} for r in rows]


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
                if any(
                    t in err_lower
                    for t in [
                        "404", "not_found", "no longer available", "deprecated",
                        "429", "resource_exhausted", "quota",
                        "500", "503", "unavailable", "overloaded", "internal",
                    ]
                ):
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


async def _tts_async(text: str, gender: str, lang: str = "en") -> bytes:
    clean = re.sub(r"[*_`#>\[\]]", "", text).strip() or "Ready."
    male_v, female_v = VOICE_MAP.get(lang, VOICE_MAP["en"])
    voice = male_v if gender == "boy" else female_v
    comm = edge_tts.Communicate(clean, voice=voice)
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


def generate_voice_bytes(text: str, gender: str, lang: str = "en") -> bytes | None:
    try:
        return asyncio.run(_tts_async(text, gender, lang))
    except RuntimeError:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, _tts_async(text, gender, lang)).result(timeout=15)
    except Exception:
        return None


# ==========================================================
# 4. FULL-SCREEN CHARACTER STAGE (NO TEXT CHAT, REAL-PIXEL BLINK & LIP-SYNC)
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
    inspect_phone: bool = False,
    muted: bool = False,
):
    img_path = str(GIRL_IMG_PATH if gender == "girl" else BOY_IMG_PATH)
    char_b64 = load_b64(img_path)
    if not char_b64:
        st.warning("Character image not found in assets/.")
        return

    audio_b64 = "" if (muted or not audio_bytes) else base64.b64encode(audio_bytes).decode("utf-8")
    phone_js = json.dumps(f"data:image/png;base64,{phone_img_b64}") if phone_img_b64 else "null"
    inspect_js = "true" if inspect_phone else "false"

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
          z-index: 10;
        }}
        .btn {{
          background: rgba(15, 23, 42, 0.84);
          color: #38bdf8;
          border: 1px solid rgba(56, 189, 248, 0.5);
          padding: 8px 14px;
          border-radius: 999px;
          font-size: 13px;
          font-weight: 600;
          cursor: pointer;
          backdrop-filter: blur(8px);
        }}
      </style>
    </head>
    <body>
      <div class="stage">
        <canvas id="charCanvas"></canvas>
        <div class="controls">
          <button id="playBtn" class="btn" style="display:none;">🔊 Tap to Hear</button>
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
        const inspectMode = {inspect_js};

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
            playBtn.textContent = "🔊 Replay";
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

        function drawRealPixelRegion(cxNorm, cyNorm, rxNorm, ryNorm, scaleY, shiftY, offX, offY, dW, dH, tilt) {{
          const sx = (cxNorm - rxNorm) * charImg.width;
          const sy = (cyNorm - ryNorm) * charImg.height;
          const sw = rxNorm * 2 * charImg.width;
          const sh = ryNorm * 2 * charImg.height;

          const dx = offX + (cxNorm - rxNorm) * dW;
          const dy = offY + (cyNorm - ryNorm) * dH + shiftY;
          const dw = rxNorm * 2 * dW;
          const dh = ryNorm * 2 * dH * scaleY;

          ctx.save();
          ctx.translate(offX + dW / 2, offY + dH / 2);
          ctx.rotate(tilt);
          ctx.translate(-(offX + dW / 2), -(offY + dH / 2));

          ctx.beginPath();
          ctx.ellipse(dx + dw / 2, dy + (ryNorm * 2 * dH) / 2, dw * 0.5, (ryNorm * 2 * dH) * 0.5, 0, 0, Math.PI * 2);
          ctx.clip();
          ctx.drawImage(
            charImg,
            sx, sy, sw, sh,
            dx, dy + ((ryNorm * 2 * dH) - dh) / 2, dw, dh
          );
          ctx.restore();
        }}

        function draw(now) {{
          requestAnimationFrame(draw);
          if (!charImg.complete) return;

          const cw = canvas.clientWidth;
          const ch = canvas.clientHeight;
          ctx.clearRect(0, 0, cw, ch);

          const scale = Math.min(cw / charImg.width, ch / charImg.height);
          const drawW = charImg.width * scale;
          const drawH = charImg.height * scale;
          const offsetX = (cw - drawW) / 2;
          const offsetY = (ch - drawH) / 2;

          const t = (now - startTime) / 1000;
          const breath = Math.sin(t * 2.1) * 1.6;
          const swayX = Math.sin(t * 0.85) * 1.2;
          const tilt = Math.sin(t * 0.7) * 0.005;

          const baseOffX = offsetX + swayX;
          const baseOffY = offsetY + breath;

          ctx.save();
          ctx.translate(baseOffX + drawW / 2, baseOffY + drawH / 2);
          ctx.rotate(tilt);
          ctx.drawImage(charImg, -drawW / 2, -drawH / 2, drawW, drawH);
          ctx.restore();

          // Real-pixel Eye Blinking (more frequent when inspecting a photo)
          const blinkPeriod = inspectMode ? 2.2 : 3.6;
          const blinkCycle = t % blinkPeriod;
          if (blinkCycle > blinkPeriod - 0.16) {{
            const blinkAmt = Math.sin(((blinkCycle - (blinkPeriod - 0.16)) / 0.16) * Math.PI);
            const eyeScaleY = Math.max(0.18, 1.0 - blinkAmt * 0.82);
            [eyeL, eyeR].forEach((eye) => {{
              drawRealPixelRegion(eye.x, eye.y, eye.r * 1.4, eye.r * 0.9, eyeScaleY, 0, baseOffX, baseOffY, drawW, drawH, tilt);
            }});
          }}

          // Virtual Phone Screen + Inspect Lift Animation when photo is sent
          if (phoneImg && phoneImg.complete) {{
            const lift = inspectMode ? Math.min(1, t * 0.8) : 0;
            const px = baseOffX + (phoneCfg.x + (0.5 - phoneCfg.x - phoneCfg.w / 2) * lift * 0.65) * drawW;
            const py = baseOffY + (phoneCfg.y - lift * 0.08) * drawH;
            const pw = phoneCfg.w * drawW * (1 + lift * 0.85);
            const ph = phoneCfg.h * drawH * (1 + lift * 0.85);

            ctx.save();
            ctx.fillStyle = "rgba(10, 15, 35, 0.95)";
            ctx.beginPath();
            ctx.roundRect(px - 4, py - 6, pw + 8, ph + 12, 10);
            ctx.fill();
            ctx.strokeStyle = "rgba(56, 189, 248, 0.8)";
            ctx.lineWidth = 2;
            ctx.stroke();

            ctx.beginPath();
            ctx.roundRect(px, py, pw, ph, 6);
            ctx.clip();
            ctx.drawImage(phoneImg, px, py, pw, ph);
            ctx.restore();
          }}

          // Real-time Audio-Driven Lip-Sync
          let targetMouth = 0;
          if (isSpeaking && analyser && dataArray) {{
            analyser.getByteFrequencyData(dataArray);
            let sum = 0;
            for (let i = 2; i < 32; i++) sum += dataArray[i];
            const avg = sum / 30;
            targetMouth = Math.min(1, Math.max(0, (avg - 12) / 85));
          }}
          mouthOpen += (targetMouth - mouthOpen) * 0.45;

          if (mouthOpen > 0.04) {{
            const lipScaleY = 1.0 + mouthOpen * 0.65;
            const jawDrop = mouthOpen * 2.5;
            drawRealPixelRegion(
              mouthCfg.x,
              mouthCfg.y + 0.008,
              mouthCfg.w * 0.95,
              mouthCfg.w * 0.55,
              lipScaleY,
              jawDrop,
              baseOffX,
              baseOffY,
              drawW,
              drawH,
              tilt
            );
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
    components.html(html, height=540)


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
# 6. SIDEBAR (Memories, Character Switch, Study Mode)
# ==========================================================
if "muted" not in st.session_state:
    st.session_state.muted = False
if "last_audio" not in st.session_state:
    st.session_state.last_audio = None
if "last_phone_img" not in st.session_state:
    st.session_state.last_phone_img = None
if "blackboard" not in st.session_state:
    st.session_state.blackboard = None
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=64)
    st.subheader(f"Hi, {user['name']}!")
    st.caption(f"NIVORA ({user['character_gender'].title()})")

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
# 7. FULL-SCREEN CHARACTER + BLACKBOARD + VOICE-ONLY BAR
# ==========================================================
if st.session_state.blackboard:
    bb = st.session_state.blackboard
    c_bb, c_close = st.columns([6, 1])
    c_bb.markdown(f"### 🧑‍🏫 Blackboard: {bb.get('title', 'Study Topic')}")
    if c_close.button("✖ Close Board", use_container_width=True):
        st.session_state.blackboard = None
        st.rerun()
    st.markdown(
        f"""
        <div style="background:#0a2a1e;border:6px solid #5c3a21;border-radius:14px;padding:18px;color:#e2f5ea;">
          <p style="font-size:16px;font-weight:600;">{bb.get('summary', '')}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for eq in bb.get("equations", []):
        st.code(eq)
    for s in bb.get("steps", []):
        st.markdown(f"**Step {s.get('step_number')}: {s.get('heading')}** — {s.get('explanation')}")

render_character_stage(
    user["character_gender"],
    audio_bytes=st.session_state.last_audio,
    phone_img_b64=st.session_state.last_phone_img,
    inspect_phone=bool(st.session_state.last_phone_img),
    muted=st.session_state.muted,
)

# Minimal Voice-First Bottom Control Bar: '+' | Direct Voice Mic | Mute/Unmute
col_plus, col_mic, col_mute = st.columns([1, 5, 1])

with col_plus:
    uploaded_img = st.file_uploader(
        "+",
        type=["png", "jpg", "jpeg", "webp"],
        key="plus_uploader",
    )

with col_mic:
    voice_input = st.audio_input("Speak to NIVORA", label_visibility="collapsed")

with col_mute:
    mute_label = "🔇 Unmute" if st.session_state.muted else "🔊 Mute"
    if st.button(mute_label, use_container_width=True):
        st.session_state.muted = not st.session_state.muted
        st.rerun()

# Handle Direct Voice-to-Voice (with optional '+' image!)
if voice_input is not None:
    audio_in_bytes = voice_input.read()
    in_hash = hashlib.md5(audio_in_bytes).hexdigest()

    if in_hash != st.session_state.last_audio_hash:
        st.session_state.last_audio_hash = in_hash

        img_bytes = uploaded_img.read() if uploaded_img else None
        if img_bytes:
            st.session_state.last_phone_img = base64.b64encode(img_bytes).decode()

        mems = db_list_memories(user["id"])
        mem_text = "\n".join(f"- {m['content']}" for m in mems[:12])

        sys_prompt = f"""You are NIVORA, a warm, intelligent 3D AI Voice Companion talking directly to {user['name']}.
Long-term memories about {user['name']}:
{mem_text}

CRITICAL VOICE & MULTILINGUAL RULES:
1. Understand the user's spoken audio in ANY Indian language (Bengali, Hindi, Tamil, Telugu, Marathi, Gujarati, etc.) or English.
2. Reply naturally in the EXACT SAME language the user spoke, using conversational spoken sentences (no markdown bullets or asterisks).
3. Always prefix your response with a language tag: <LANG>bn</LANG> (or hi, en, ta, te, mr, gu, kn, ml).
4. If the user asks to explain a study topic, math, science, or says they don't understand (or asks to show on the board), append:
   <BLACKBOARD_JSON>{{"title":"Topic","summary":"Clear summary","equations":["..."],"steps":[{{"step_number":1,"heading":"Step","explanation":"Explanation in user's language"}}]}}</BLACKBOARD_JSON>
   AND explain the entire topic aloud in your voice response!
5. If the user shared a personal fact/preference, append <MEMORY>standalone fact in English</MEMORY> at the end so it is saved forever.
"""

        with st.spinner("NIVORA is listening..."):
            try:
                parts = [types.Part.from_bytes(data=audio_in_bytes, mime_type="audio/wav")]
                if img_bytes:
                    parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

                resp = call_gemini_auto(
                    [types.Content(role="user", parts=parts)],
                    config=types.GenerateContentConfig(system_instruction=sys_prompt, temperature=0.7),
                    is_image=False,
                )
                raw_reply = (resp.text or "").strip()

                # Extract Language tag
                lang_match = re.search(r"<LANG>([a-z]{2})</LANG>", raw_reply)
                detected_lang = lang_match.group(1) if lang_match else "en"
                clean_reply = re.sub(r"<LANG>.*?</LANG>", "", raw_reply).strip()

                # Extract Memory tag
                mem_match = re.search(r"<MEMORY>(.*?)</MEMORY>", clean_reply, re.DOTALL)
                if mem_match:
                    db_add_memory(user["id"], "fact", mem_match.group(1).strip())
                clean_reply = re.sub(r"<MEMORY>.*?</MEMORY>", "", clean_reply, flags=re.DOTALL).strip()

                # Extract Blackboard JSON
                bb_match = re.search(r"<BLACKBOARD_JSON>\s*(.*?)\s*</BLACKBOARD_JSON>", clean_reply, re.DOTALL)
                if bb_match:
                    try:
                        st.session_state.blackboard = json.loads(bb_match.group(1))
                    except Exception:
                        pass
                clean_reply = re.sub(r"<BLACKBOARD_JSON>.*?</BLACKBOARD_JSON>", "", clean_reply, flags=re.DOTALL).strip()

                # Generate Natural Male/Female Voice in the user's exact language
                voice_bytes = generate_voice_bytes(clean_reply, user["character_gender"], lang=detected_lang)
                st.session_state.last_audio = voice_bytes
            except Exception as err:
                st.error(f"NIVORA error: {err}")
                st.stop()
        st.rerun()
