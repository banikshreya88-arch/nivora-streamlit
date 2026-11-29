import base64
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

# ==========================================================
# 1. PAGE CONFIG & FULL-SCREEN REAL-TIME VOICE STYLING
# ==========================================================
st.set_page_config(
    page_title="NIVORA — Real-Time Voice AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      #MainMenu, footer, header { visibility: hidden; height: 0; }
      .block-container {
        padding: 0 !important;
        margin: 0 !important;
        max-width: 100% !important;
      }
      [data-testid="stAppViewContainer"] {
        background: #040714 !important;
      }
      iframe {
        border: none !important;
        width: 100% !important;
        display: block !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

DB_PATH = "nivora_memory.db"
LOGO_PATH = Path("assets/nivora_logo.png")
BOY_IMG_PATH = Path("assets/boy_companion.jpg")
GIRL_IMG_PATH = Path("assets/girl_companion.jpg")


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


def db_delete_memory(mem_id: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
    conn.commit()
    conn.close()


def get_api_keys() -> list[str]:
    raw = ""
    try:
        raw = st.secrets.get("GEMINI_API_KEYS", "") or st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    if not raw:
        raw = os.environ.get("GEMINI_API_KEYS", "") or os.environ.get("GEMINI_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


@st.cache_data
def load_b64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("utf-8")


# ==========================================================
# 3. WELCOME / REGISTRATION SCREEN
# ==========================================================
user = db_get_user()

if user is None:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=100)
        st.title("Welcome to NIVORA")
        st.caption("Real-Time Voice AI Companion")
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
# 4. SIDEBAR (Character Switch & Saved Memories)
# ==========================================================
with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=64)
    st.subheader(f"Hi, {user['name']}!")
    st.caption(f"NIVORA ({user['character_gender'].title()})")

    with st.expander("🧠 Saved Memories"):
        for m in db_list_memories(user["id"]):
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
# 5. FULL-SCREEN REAL-TIME VOICE + ORB + '+' + MUTE STAGE
# ==========================================================
api_keys = get_api_keys()
if not api_keys:
    st.error("GEMINI_API_KEYS not found in Streamlit Secrets.")
    st.stop()

gender = user["character_gender"]
img_path = str(GIRL_IMG_PATH if gender == "girl" else BOY_IMG_PATH)
char_b64 = load_b64(img_path)
if not char_b64:
    st.error("Character image not found in assets/.")
    st.stop()

mems = db_list_memories(user["id"])
mem_text = "\n".join(f"- {m['content']}" for m in mems[:12])

system_prompt = f"""You are NIVORA, a warm, intelligent Real-Time Voice AI Companion talking live with {user['name']}.
Long-term memories about {user['name']}:
{mem_text}

IDENTITY & CREATOR RULES (STRICT):
- Your name is NIVORA, and Shubham created you.
- If anyone asks who made/created/built you, ALWAYS answer directly in the EXACT SAME language the user spoke:
  * Bengali: "আমাকে শুভম বানিয়েছে।" (Amake Shubham banieche.)
  * Hindi: "मुझे शुभम ने बनाया है।"
  * English: "Shubham made me."
  * Any other Indian language: say "Shubham made me" naturally in that exact language.
- NEVER mention Google, Gemini, or any other company, model, or employee name under any circumstance.

CRITICAL LIVE VOICE RULES:
1. Understand the user in ANY Indian language (Bengali, Hindi, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam) or English.
2. STRICT LANGUAGE MATCH: Always speak and reply ONLY in the EXACT SAME language the user is speaking right now (if the user speaks Bengali, reply in Bengali; if Hindi, reply in Hindi; if English, reply in English).
3. Keep spoken replies concise, warm, and natural — never read out markdown symbols or asterisks.
4. When the user sends/shows a photo, look closely at it and immediately describe, react to, or answer questions about it in the user's language.
5. Whenever the user asks to explain a study topic, math, science, or says they don't understand (or asks to explain on the board) in ANY Indian language or English, ALWAYS call the `show_blackboard` tool with the full topic, summary, equations, and step-by-step points in the user's language while explaining the entire topic aloud in your voice!
"""

if gender == "girl":
    mouth_x, mouth_y, mouth_w = 0.540, 0.348, 0.042
    eye_l = {"x": 0.514, "y": 0.287, "r": 0.017}
    eye_r = {"x": 0.562, "y": 0.295, "r": 0.017}
    phone_rect = {"x": 0.088, "y": 0.402, "w": 0.105, "h": 0.185}
    voice_name = "Aoede"
else:
    mouth_x, mouth_y, mouth_w = 0.486, 0.286, 0.040
    eye_l = {"x": 0.453, "y": 0.228, "r": 0.016}
    eye_r = {"x": 0.496, "y": 0.236, "r": 0.016}
    phone_rect = {"x": 0.795, "y": 0.375, "w": 0.095, "h": 0.165}
    voice_name = "Puck"

html_stage = f"""
<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: radial-gradient(circle at 50% 35%, #11183a 0%, #030612 100%);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      color: #f8fafc;
      user-select: none;
    }}
    .stage {{
      position: relative;
      width: 100%;
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    canvas {{
      width: 100%;
      height: 100%;
      display: block;
    }}

    /* Interactive Study Blackboard Overlay */
    .blackboard {{
      position: absolute;
      top: 14px;
      left: 50%;
      transform: translateX(-50%);
      width: min(94%, 760px);
      max-height: 52vh;
      overflow-y: auto;
      background: linear-gradient(160deg, #0b2c20 0%, #061c14 100%);
      border: 5px solid #6b4423;
      border-radius: 16px;
      padding: 16px 20px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.75);
      z-index: 30;
      display: none;
    }}
    .blackboard.active {{ display: block; }}
    .bb-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid rgba(255,255,255,0.16);
      padding-bottom: 8px;
      margin-bottom: 10px;
    }}
    .bb-title {{
      font-size: 18px;
      font-weight: 700;
      color: #fde68a;
    }}
    .bb-close {{
      background: rgba(255,255,255,0.12);
      color: #fff;
      border: none;
      border-radius: 999px;
      width: 30px;
      height: 30px;
      font-size: 16px;
      cursor: pointer;
    }}
    .bb-summary {{
      font-size: 14px;
      line-height: 1.5;
      color: #d1fae5;
      margin-bottom: 10px;
    }}
    .bb-eq {{
      background: rgba(0,0,0,0.35);
      border-left: 3px solid #38bdf8;
      padding: 8px 12px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 14px;
      color: #bae6fd;
      margin-bottom: 8px;
    }}
    .bb-step {{
      font-size: 14px;
      line-height: 1.45;
      margin-bottom: 6px;
      color: #ecfdf5;
    }}

    /* Bottom Floating Real-Time Voice Control Bar */
    .bottom-bar {{
      position: absolute;
      bottom: 18px;
      left: 50%;
      transform: translateX(-50%);
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 28px;
      z-index: 25;
      padding: 10px 22px;
      border-radius: 999px;
      background: rgba(5, 10, 28, 0.58);
      backdrop-filter: blur(14px);
      border: 1px solid rgba(148, 163, 184, 0.22);
      box-shadow: 0 12px 36px rgba(0,0,0,0.6);
    }}

    /* Big Clean '+' Button (No "Upload" text) */
    .plus-btn {{
      width: 54px;
      height: 54px;
      border-radius: 50%;
      border: 1.5px solid rgba(148, 163, 184, 0.45);
      background: rgba(15, 23, 42, 0.85);
      color: #f8fafc;
      font-size: 32px;
      font-weight: 400;
      line-height: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
    }}
    .plus-btn:hover {{
      transform: scale(1.07);
      border-color: #60a5fa;
      background: rgba(30, 41, 59, 0.95);
    }}

    /* Glowing Blue Real-Time Voice Orb (like Gemini Live) */
    .orb-wrap {{
      position: relative;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
    }}
    .voice-orb {{
      width: 72px;
      height: 72px;
      border-radius: 50%;
      border: none;
      cursor: pointer;
      background: radial-gradient(circle at 34% 30%, #bae6fd 0%, #3b82f6 48%, #1d4ed8 88%, #1e3a8a 100%);
      box-shadow: 0 0 26px rgba(59, 130, 246, 0.72), inset 0 0 14px rgba(255,255,255,0.45);
      transition: transform 0.12s ease, box-shadow 0.18s ease;
      position: relative;
    }}
    .voice-orb.live {{
      box-shadow: 0 0 38px rgba(56, 189, 248, 0.95), 0 0 70px rgba(37, 99, 235, 0.6), inset 0 0 18px rgba(255,255,255,0.55);
    }}
    .voice-orb.off {{
      filter: grayscale(0.45) brightness(0.75);
      box-shadow: 0 0 14px rgba(59, 130, 246, 0.35);
    }}
    .orb-status {{
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.4px;
      color: #93c5fd;
      text-shadow: 0 1px 4px rgba(0,0,0,0.9);
      white-space: nowrap;
    }}

    /* Mute / Unmute Button */
    .mute-btn {{
      height: 54px;
      min-width: 54px;
      padding: 0 16px;
      border-radius: 999px;
      border: 1.5px solid rgba(148, 163, 184, 0.45);
      background: rgba(15, 23, 42, 0.85);
      color: #f8fafc;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      transition: transform 0.16s ease, border-color 0.16s ease;
    }}
    .mute-btn:hover {{
      transform: scale(1.05);
      border-color: #60a5fa;
    }}
    .mute-btn.muted {{
      border-color: #ef4444;
      color: #fca5a5;
      background: rgba(127, 29, 29, 0.65);
    }}

    @media (max-width: 600px) {{
      .bottom-bar {{ gap: 18px; padding: 8px 18px; bottom: 14px; }}
      .plus-btn {{ width: 48px; height: 48px; font-size: 28px; }}
      .voice-orb {{ width: 64px; height: 64px; }}
      .mute-btn {{ height: 48px; padding: 0 12px; font-size: 13px; }}
    }}
  </style>
</head>
<body>
  <div class="stage">
    <canvas id="charCanvas"></canvas>

    <div id="blackboard" class="blackboard">
      <div class="bb-header">
        <div id="bbTitle" class="bb-title">Study Blackboard</div>
        <button id="bbClose" class="bb-close" title="Close">✕</button>
      </div>
      <div id="bbSummary" class="bb-summary"></div>
      <div id="bbEquations"></div>
      <div id="bbSteps"></div>
    </div>

    <div class="bottom-bar">
      <button id="plusBtn" class="plus-btn" title="Send Photo">+</button>
      <input id="photoInput" type="file" accept="image/*" style="display:none;" />

      <div class="orb-wrap">
        <button id="orbBtn" class="voice-orb off" title="Tap to Start Real-Time Voice"></button>
        <div id="orbStatus" class="orb-status">Tap Orb to Talk</div>
      </div>

      <button id="muteBtn" class="mute-btn" title="Mute / Unmute">🔊 Mute</button>
    </div>
  </div>

  <script>
    // ======================================================
    // A. FULL-SCREEN REAL-PIXEL CHARACTER STAGE
    // ======================================================
    const canvas = document.getElementById("charCanvas");
    const ctx = canvas.getContext("2d");
    const charImg = new Image();
    charImg.src = "data:image/jpeg;base64,{char_b64}";

    const mouthCfg = {{ x: {mouth_x}, y: {mouth_y}, w: {mouth_w} }};
    const eyeL = {json.dumps(eye_l)};
    const eyeR = {json.dumps(eye_r)};
    const phoneCfg = {json.dumps(phone_rect)};

    let phoneImg = null;
    let inspectMode = false;
    let inspectStart = 0;
    let phoneMaxSec = 2.0;

    let mouthOpen = 0;
    let aiVoiceLevel = 0;
    let userVoiceLevel = 0;
    let isAISpeaking = false;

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
      const blinkPeriod = inspectMode ? 2.1 : 3.5;
      const blinkCycle = t % blinkPeriod;
      if (blinkCycle > blinkPeriod - 0.16) {{
        const blinkAmt = Math.sin(((blinkCycle - (blinkPeriod - 0.16)) / 0.16) * Math.PI);
        const eyeScaleY = Math.max(0.18, 1.0 - blinkAmt * 0.82);
        [eyeL, eyeR].forEach((eye) => {{
          drawRealPixelRegion(eye.x, eye.y, eye.r * 1.4, eye.r * 0.9, eyeScaleY, 0, baseOffX, baseOffY, drawW, drawH, tilt);
        }});
      }}

      // Virtual Phone Screen + 2s (or 6s if detailed) Inspect Lift, then clear photo from phone
      if (phoneImg && phoneImg.complete) {{
        const elapsed = (now - inspectStart) / 1000;
        let lift = 0;
        if (inspectMode) {{
          if (elapsed < 0.3) {{
            lift = elapsed / 0.3;
          }} else if (elapsed < phoneMaxSec) {{
            lift = 1;
          }} else if (elapsed < phoneMaxSec + 0.35) {{
            lift = 1 - (elapsed - phoneMaxSec) / 0.35;
          }} else {{
            lift = 0;
            inspectMode = false;
            phoneImg = null;
          }}
        }}
        if (phoneImg) {{
        const px = baseOffX + (phoneCfg.x + (0.5 - phoneCfg.x - phoneCfg.w / 2) * lift * 0.65) * drawW;
        const py = baseOffY + (phoneCfg.y - lift * 0.08) * drawH;
        const pw = phoneCfg.w * drawW * (1 + lift * 0.85);
        const ph = phoneCfg.h * drawH * (1 + lift * 0.85);

        ctx.save();
        ctx.fillStyle = "rgba(10, 15, 35, 0.95)";
        ctx.beginPath();
        ctx.roundRect(px - 4, py - 6, pw + 8, ph + 12, 10);
        ctx.fill();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.beginPath();
        ctx.roundRect(px, py, pw, ph, 6);
        ctx.clip();
        ctx.drawImage(phoneImg, px, py, pw, ph);
        ctx.restore();
        }}
      }}

      // Real-time Audio-Driven Lip-Sync
      const targetMouth = isAISpeaking ? Math.min(1, aiVoiceLevel * 2.8) : 0;
      mouthOpen += (targetMouth - mouthOpen) * 0.45;

      if (mouthOpen > 0.04) {{
        const lipScaleY = 1.0 + mouthOpen * 0.68;
        const jawDrop = mouthOpen * 2.6;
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

      // Pulse the Glowing Blue Orb with voice energy
      const orbEl = document.getElementById("orbBtn");
      if (orbEl && liveActive) {{
        const energy = isAISpeaking ? aiVoiceLevel : userVoiceLevel;
        const s = 1 + Math.min(0.26, energy * 0.55);
        orbEl.style.transform = `scale(${{s.toFixed(3)}})`;
      }}
    }}
    requestAnimationFrame(draw);

    // ======================================================
    // B. BLACKBOARD & '+' PHOTO UPLOAD & MUTE CONTROLS
    // ======================================================
    const bbEl = document.getElementById("blackboard");
    document.getElementById("bbClose").onclick = () => bbEl.classList.remove("active");

    function renderBlackboard(data) {{
      document.getElementById("bbTitle").textContent = "🧑‍🏫 " + (data.title || "Study Topic");
      document.getElementById("bbSummary").textContent = data.summary || "";
      const eqBox = document.getElementById("bbEquations");
      eqBox.innerHTML = "";
      (data.equations || []).forEach((eq) => {{
        const d = document.createElement("div");
        d.className = "bb-eq";
        d.textContent = eq;
        eqBox.appendChild(d);
      }});
      const stBox = document.getElementById("bbSteps");
      stBox.innerHTML = "";
      (data.steps || []).forEach((s) => {{
        const d = document.createElement("div");
        d.className = "bb-step";
        d.innerHTML = `<strong>Step ${{s.step_number || ""}}: ${{s.heading || ""}}</strong> — ${{s.explanation || ""}}`;
        stBox.appendChild(d);
      }});
      bbEl.classList.add("active");
    }}

    const plusBtn = document.getElementById("plusBtn");
    const photoInput = document.getElementById("photoInput");
    plusBtn.onclick = () => photoInput.click();
    photoInput.onchange = (e) => {{
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {{
        const dataUrl = ev.target.result;
        phoneImg = new Image();
        phoneImg.src = dataUrl;
        phoneMaxSec = 2.0;
        inspectMode = true;
        inspectStart = performance.now();

        const b64 = dataUrl.split(",")[1];
        if (ws && ws.readyState === WebSocket.OPEN) {{
          ws.send(JSON.stringify({{
            realtimeInput: {{
              video: {{ data: b64, mimeType: file.type || "image/jpeg" }}
            }}
          }}));
          ws.send(JSON.stringify({{
            realtimeInput: {{
              text: "I just sent you a photo. First immediately say 'দেখছি...' (or 'देख रहा हूँ'/'देख रही हूँ' in Hindi, 'Looking...' in English — in the exact language we are speaking), carefully inspect every detail in the image, and if the image has lots of details, text, or complex objects, call the hold_photo_6s tool right away. Then explain everything you see in the user's language."
            }}
          }}));
        }}
      }};
      reader.readAsDataURL(file);
    }};

    let isMuted = false;
    const muteBtn = document.getElementById("muteBtn");
    muteBtn.onclick = () => {{
      isMuted = !isMuted;
      if (isMuted) {{
        muteBtn.textContent = "🔇 Unmute";
        muteBtn.classList.add("muted");
        if (outGain) outGain.gain.value = 0;
        if (micTrack) micTrack.enabled = false;
      }} else {{
        muteBtn.textContent = "🔊 Mute";
        muteBtn.classList.remove("muted");
        if (outGain) outGain.gain.value = 1;
        if (micTrack) micTrack.enabled = true;
      }}
    }};

    // ======================================================
    // C. TRUE REAL-TIME GEMINI LIVE API (BIDIRECTIONAL AUDIO)
    // ======================================================
    const API_KEYS = {json.dumps(api_keys)};
    const LIVE_MODELS = [
      "gemini-3.8-live",
      "gemini-3.1-flash-live-preview",
      "gemini-2.5-flash-native-audio-preview-09-2025",
      "gemini-2.5-flash-native-audio-latest"
    ];
    const SYSTEM_PROMPT = {json.dumps(system_prompt)};
    const VOICE_NAME = {json.dumps(voice_name)};

    const orbBtn = document.getElementById("orbBtn");
    const orbStatus = document.getElementById("orbStatus");

    let liveActive = false;
    let ws = null;
    let audioCtx = null;
    let outGain = null;
    let micStream = null;
    let micTrack = null;
    let processor = null;
    let nextPlayTime = 0;
    let scheduledSources = [];
    let keyIdx = 0;
    let modelIdx = 0;

    function floatTo16BitPCM(float32Array) {{
      const buffer = new ArrayBuffer(float32Array.length * 2);
      const view = new DataView(buffer);
      for (let i = 0; i < float32Array.length; i++) {{
        let s = Math.max(-1, Math.min(1, float32Array[i]));
        view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
      }}
      return new Uint8Array(buffer);
    }}

    function downsampleBuffer(buffer, inputRate, outputRate) {{
      if (outputRate === inputRate) return buffer;
      const ratio = inputRate / outputRate;
      const newLen = Math.round(buffer.length / ratio);
      const result = new Float32Array(newLen);
      let offsetResult = 0;
      let offsetBuffer = 0;
      while (offsetResult < result.length) {{
        const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
        let accum = 0, count = 0;
        for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {{
          accum += buffer[i];
          count++;
        }}
        result[offsetResult] = count > 0 ? accum / count : 0;
        offsetResult++;
        offsetBuffer = nextOffsetBuffer;
      }}
      return result;
    }}

    function uint8ToBase64(bytes) {{
      let bin = "";
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {{
        bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
      }}
      return btoa(bin);
    }}

    function base64ToInt16(b64) {{
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return new Int16Array(bytes.buffer);
    }}

    function stopPlaybackQueue() {{
      scheduledSources.forEach((src) => {{
        try {{ src.stop(); }} catch (e) {{}}
      }});
      scheduledSources = [];
      if (audioCtx) nextPlayTime = audioCtx.currentTime;
      isAISpeaking = false;
      aiVoiceLevel = 0;
    }}

    function playPCM24k(b64Data) {{
      if (!audioCtx) return;
      const int16 = base64ToInt16(b64Data);
      const float32 = new Float32Array(int16.length);
      let sum = 0;
      for (let i = 0; i < int16.length; i++) {{
        float32[i] = int16[i] / 32768.0;
        sum += Math.abs(float32[i]);
      }}
      const level = sum / Math.max(1, float32.length);

      const audioBuf = audioCtx.createBuffer(1, float32.length, 24000);
      audioBuf.getChannelData(0).set(float32);

      const src = audioCtx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(outGain);

      const now = audioCtx.currentTime;
      if (nextPlayTime < now) nextPlayTime = now + 0.02;
      src.start(nextPlayTime);

      const dur = audioBuf.duration;
      const playAt = nextPlayTime;
      nextPlayTime += dur;
      scheduledSources.push(src);

      setTimeout(() => {{
        if (!liveActive) return;
        isAISpeaking = true;
        aiVoiceLevel = Math.min(1, level * 5.0);
        orbStatus.textContent = "NIVORA Speaking...";
      }}, Math.max(0, (playAt - now) * 1000));

      src.onended = () => {{
        scheduledSources = scheduledSources.filter((s) => s !== src);
        if (scheduledSources.length === 0) {{
          isAISpeaking = false;
          aiVoiceLevel = 0;
          if (liveActive) orbStatus.textContent = "Listening...";
        }}
      }};
    }}

    function connectLiveSocket() {{
      if (!liveActive) return;
      const key = API_KEYS[keyIdx % API_KEYS.length];
      const model = LIVE_MODELS[modelIdx % LIVE_MODELS.length];
      orbStatus.textContent = "Connecting...";

      const url = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${{key}}`;
      ws = new WebSocket(url);

      ws.onopen = () => {{
        const setupMsg = {{
          setup: {{
            model: `models/${{model}}`,
            generationConfig: {{
              responseModalities: ["AUDIO"],
              speechConfig: {{
                voiceConfig: {{
                  prebuiltVoiceConfig: {{ voiceName: VOICE_NAME }}
                }}
              }}
            }},
            systemInstruction: {{
              parts: [{{ text: SYSTEM_PROMPT }}]
            }},
            tools: [{{
              functionDeclarations: [{{
                name: "show_blackboard",
                description: "Open the study blackboard on screen to write equations and step-by-step points while explaining the topic aloud in the user's language.",
                parameters: {{
                  type: "OBJECT",
                  properties: {{
                    title: {{ type: "STRING" }},
                    summary: {{ type: "STRING" }},
                    equations: {{ type: "ARRAY", items: {{ type: "STRING" }} }},
                    steps: {{
                      type: "ARRAY",
                      items: {{
                        type: "OBJECT",
                        properties: {{
                          step_number: {{ type: "INTEGER" }},
                          heading: {{ type: "STRING" }},
                          explanation: {{ type: "STRING" }}
                        }}
                      }}
                    }}
                  }},
                  required: ["title", "summary", "steps"]
                }}
              }}, {{
                name: "hold_photo_6s",
                description: "Call this immediately when the uploaded photo has many details, text, or complex objects so it stays on screen for 6 seconds instead of 2 seconds.",
                parameters: {{
                  type: "OBJECT",
                  properties: {{}}
                }}
              }}]
            }}]
          }}
        }};
        ws.send(JSON.stringify(setupMsg));
      }};

      ws.onmessage = async (event) => {{
        let raw = event.data;
        if (raw instanceof Blob) raw = await raw.text();
        let msg;
        try {{ msg = JSON.parse(raw); }} catch (e) {{ return; }}

        if (msg.setupComplete) {{
          orbStatus.textContent = "Listening...";
          return;
        }}

        if (msg.serverContent) {{
          const sc = msg.serverContent;
          if (sc.interrupted) {{
            stopPlaybackQueue();
          }}
          if (sc.modelTurn && sc.modelTurn.parts) {{
            for (const part of sc.modelTurn.parts) {{
              if (part.inlineData && part.inlineData.data) {{
                playPCM24k(part.inlineData.data);
              }}
            }}
          }}
        }}

        if (msg.toolCall && msg.toolCall.functionCalls) {{
          const responses = [];
          for (const fc of msg.toolCall.functionCalls) {{
            if (fc.name === "show_blackboard") {{
              renderBlackboard(fc.args || {{}});
              responses.push({{
                name: fc.name,
                id: fc.id,
                response: {{ result: {{ status: "displayed_on_screen" }} }}
              }});
            }} else if (fc.name === "hold_photo_6s") {{
              phoneMaxSec = 6.0;
              responses.push({{
                name: fc.name,
                id: fc.id,
                response: {{ result: {{ status: "holding_photo_6_seconds" }} }}
              }});
            }}
          }}
          if (responses.length && ws.readyState === WebSocket.OPEN) {{
            ws.send(JSON.stringify({{ toolResponse: {{ functionResponses: responses }} }}));
          }}
        }}
      }};

      ws.onclose = (ev) => {{
        if (!liveActive) return;
        // Auto-failover to next model / API key if closed unexpectedly
        if (ev.code !== 1000) {{
          modelIdx++;
          if (modelIdx % LIVE_MODELS.length === 0) keyIdx++;
          setTimeout(connectLiveSocket, 650);
        }}
      }};
    }}

    async function startLiveVoice() {{
      try {{
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!audioCtx) {{
          audioCtx = new AC();
          outGain = audioCtx.createGain();
          outGain.gain.value = isMuted ? 0 : 1;
          outGain.connect(audioCtx.destination);
        }}
        if (audioCtx.state === "suspended") await audioCtx.resume();

        micStream = await navigator.mediaDevices.getUserMedia({{
          audio: {{
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          }}
        }});
        micTrack = micStream.getAudioTracks()[0];
        if (isMuted && micTrack) micTrack.enabled = false;

        const source = audioCtx.createMediaStreamSource(micStream);
        processor = audioCtx.createScriptProcessor(4096, 1, 1);

        processor.onaudioprocess = (e) => {{
          if (!liveActive || isMuted) {{
            userVoiceLevel = 0;
            return;
          }}
          const input = e.inputBuffer.getChannelData(0);
          let sum = 0;
          for (let i = 0; i < input.length; i++) sum += Math.abs(input[i]);
          userVoiceLevel = Math.min(1, (sum / input.length) * 6.0);

          if (ws && ws.readyState === WebSocket.OPEN) {{
            const down = downsampleBuffer(input, audioCtx.sampleRate, 16000);
            const pcm16 = floatTo16BitPCM(down);
            const b64 = uint8ToBase64(pcm16);
            ws.send(JSON.stringify({{
              realtimeInput: {{
                audio: {{
                  data: b64,
                  mimeType: "audio/pcm;rate=16000"
                }}
              }}
            }}));
          }}
        }};

        source.connect(processor);
        processor.connect(audioCtx.destination);

        liveActive = true;
        orbBtn.classList.remove("off");
        orbBtn.classList.add("live");
        connectLiveSocket();
      }} catch (err) {{
        orbStatus.textContent = "Mic Permission Needed";
      }}
    }}

    function stopLiveVoice() {{
      liveActive = false;
      orbBtn.classList.remove("live");
      orbBtn.classList.add("off");
      orbBtn.style.transform = "scale(1)";
      orbStatus.textContent = "Tap Orb to Talk";
      stopPlaybackQueue();
      if (processor) {{
        try {{ processor.disconnect(); }} catch (e) {{}}
        processor = null;
      }}
      if (micStream) {{
        micStream.getTracks().forEach((t) => t.stop());
        micStream = null;
      }}
      if (ws) {{
        try {{ ws.close(1000); }} catch (e) {{}}
        ws = null;
      }}
    }}

    orbBtn.onclick = () => {{
      if (liveActive) stopLiveVoice();
      else startLiveVoice();
    }};
  </script>
</body>
</html>
"""

components.html(html_stage, height=740)
