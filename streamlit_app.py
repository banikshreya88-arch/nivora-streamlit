import asyncio
import base64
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
from PIL import Image

# ==========================================================
# 1. PAGE CONFIG & THEME
# ==========================================================
st.set_page_config(
    page_title="NIVORA — 3D AI Companion",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = "nivora_memory.db"
LOGO_PATH = Path("assets/nivora_logo.png")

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


def db_save_message(conv_id: str, user_id: str, title_hint: str, role: str, content: str, image_b64: str | None = None, blackboard: dict | None = None):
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
                # Switch model on 404/deprecated OR 500/503 overloaded/server errors
                if any(t in err_lower for t in ["404", "not_found", "no longer available", "deprecated", "500", "503", "unavailable", "overloaded", "internal"]):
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
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, _tts_async(text, gender)).result(timeout=15)
    except Exception:
        return None


# ==========================================================
# 4. 3D CHARACTER SCENE HTML (Boy/Girl, Phone, Blackboard)
# ==========================================================
def render_3d_scene(gender: str, phone_img_b64: str | None = None, walk_board: bool = False):
    img_js = json.dumps(f"data:image/png;base64,{phone_img_b64}") if phone_img_b64 else "null"
    walk_js = "true" if walk_board else "false"
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {{ margin:0; padding:0; overflow:hidden; background: radial-gradient(circle at 50% 30%, #17153b 0%, #090818 100%); height:100%; }}
      </style>
    </head>
    <body>
      <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
      <script>
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 100);
        camera.position.set(0, 2.0, 5.2);
        camera.lookAt(0, 1.4, 0);
        const renderer = new THREE.WebGLRenderer({{ antialias: true }});
        renderer.setSize(window.innerWidth, window.innerHeight);
        document.body.appendChild(renderer.domElement);

        scene.add(new THREE.AmbientLight(0x8899ff, 0.85));
        const dir = new THREE.DirectionalLight(0xffffff, 1.0);
        dir.position.set(3, 6, 5);
        scene.add(dir);
        const neonB = new THREE.PointLight(0x38bdf8, 2.2, 12);
        neonB.position.set(-2.5, 2.5, 1.5);
        scene.add(neonB);
        const neonP = new THREE.PointLight(0xa855f7, 2.0, 12);
        neonP.position.set(2.5, 2.5, 1.5);
        scene.add(neonP);

        const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 12), new THREE.MeshStandardMaterial({{ color: 0x16142e }}));
        floor.rotation.x = -Math.PI / 2;
        scene.add(floor);

        // Wall Sign
        const sc = document.createElement('canvas'); sc.width = 1024; sc.height = 384;
        const sx = sc.getContext('2d');
        sx.fillStyle = '#0b1026'; sx.fillRect(0,0,1024,384);
        sx.fillStyle = '#38bdf8'; sx.font = 'bold 74px sans-serif'; sx.textAlign = 'center';
        sx.fillText('NIVORA AI', 512, 175);
        sx.fillStyle = '#cbd5e1'; sx.font = '38px sans-serif';
        sx.fillText('Always with you...', 512, 240);
        const sign = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 1.25), new THREE.MeshBasicMaterial({{ map: new THREE.CanvasTexture(sc) }}));
        sign.position.set(1.2, 2.7, -2.5);
        scene.add(sign);

        // Chair + Desk + Phone
        const chairMat = new THREE.MeshStandardMaterial({{ color: 0x1e293b }});
        const seat = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.14, 0.9), chairMat); seat.position.set(-0.25, 0.72, 0);
        const back = new THREE.Mesh(new THREE.BoxGeometry(0.92, 1.25, 0.14), chairMat); back.position.set(-0.25, 1.38, -0.4);
        scene.add(seat, back);

        const deskTop = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.08, 0.75), new THREE.MeshStandardMaterial({{ color: 0x6b4423 }}));
        deskTop.position.set(1.25, 0.95, 0.25);
        scene.add(deskTop);

        const phoneGroup = new THREE.Group();
        phoneGroup.add(new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.58, 0.03), new THREE.MeshStandardMaterial({{ color: 0x0f172a }})));
        const pc = document.createElement('canvas'); pc.width = 256; pc.height = 512;
        const px = pc.getContext('2d');
        px.fillStyle = '#1e1b4b'; px.fillRect(0,0,256,512);
        px.fillStyle = '#38bdf8'; px.font = 'bold 110px sans-serif'; px.textAlign = 'center';
        px.fillText('N', 128, 280);
        const pTex = new THREE.CanvasTexture(pc);
        const pScreen = new THREE.Mesh(new THREE.PlaneGeometry(0.28, 0.52), new THREE.MeshBasicMaterial({{ map: pTex }}));
        pScreen.position.z = 0.017;
        phoneGroup.add(pScreen);
        phoneGroup.position.set(1.18, 1.28, 0.28);
        phoneGroup.rotation.y = -0.35;
        scene.add(phoneGroup);

        const imgUrl = {img_js};
        if (imgUrl) {{
          const im = new Image();
          im.onload = () => {{ px.drawImage(im, 0, 0, 256, 512); pTex.needsUpdate = true; }};
          im.src = imgUrl;
        }}

        // Character
        const isGirl = "{gender}" === "girl";
        const charRoot = new THREE.Group();
        const skin = new THREE.MeshStandardMaterial({{ color: 0xfad4c0 }});
        const hoodie = new THREE.MeshStandardMaterial({{ color: isGirl ? 0xf472b6 : 0x111827 }});
        const hair = new THREE.MeshStandardMaterial({{ color: 0x1e1b18 }});
        const torso = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.72, 0.34), hoodie); torso.position.y = 1.2;
        const headG = new THREE.Group(); headG.position.set(0, 1.82, 0);
        headG.add(new THREE.Mesh(new THREE.SphereGeometry(0.28, 24, 24), skin));
        const hTop = new THREE.Mesh(new THREE.SphereGeometry(0.295, 24, 24, 0, Math.PI*2, 0, Math.PI*0.58), hair); hTop.position.y = 0.02;
        headG.add(hTop);
        if (isGirl) {{
          const hBack = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.65, 0.22), hair); hBack.position.set(0, -0.18, -0.16);
          headG.add(hBack);
        }}
        const eyeM = new THREE.MeshBasicMaterial({{ color: 0x111827 }});
        const eL = new THREE.Mesh(new THREE.SphereGeometry(0.036, 12, 12), eyeM); eL.position.set(-0.095, 0.03, 0.255);
        const eR = new THREE.Mesh(new THREE.SphereGeometry(0.036, 12, 12), eyeM); eR.position.set(0.095, 0.03, 0.255);
        const mouth = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.025, 0.03), new THREE.MeshBasicMaterial({{ color: 0x991b1b }}));
        mouth.position.set(0, -0.11, 0.255);
        headG.add(eL, eR, mouth);
        charRoot.add(torso, headG);
        charRoot.position.set({walk_js} ? 1.8 : -0.25, 0, 0.05);
        scene.add(charRoot);

        const clock = new THREE.Clock();
        function animate() {{
          requestAnimationFrame(animate);
          const t = clock.getElapsedTime();
          headG.rotation.y = Math.sin(t * 0.9) * 0.1;
          torso.position.y = 1.2 + Math.sin(t * 1.8) * 0.015;
          renderer.render(scene, camera);
        }}
        animate();
      </script>
    </body>
    </html>
    """
    components.html(html, height=340)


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
        gender_choice = st.radio("Choose Your AI Character:", ["Boy (Male Voice)", "Girl (Female Voice)"], horizontal=True)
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
    st.caption(f"Companion: NIVORA ({user['character_gender'].title()})")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.conv_id = str(uuid.uuid4())
        st.rerun()

    st.session_state.study_mode = st.toggle("🎓 Study Mode", value=st.session_state.study_mode)

    st.divider()
    st.markdown("**💬 Chat History**")
    for conv in db_list_conversations(user["id"]):
        if st.button(conv["title"], key=f"conv_{conv['id']}", use_container_width=True):
            st.session_state.conv_id = conv["id"]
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

# ==========================================================
# 7. MAIN INTERFACE (3D Character + Chat + Voice + Blackboard)
# ==========================================================
msgs = db_get_messages(st.session_state.conv_id)
last_img = next((m["image_b64"] for m in reversed(msgs) if m.get("image_b64")), None)
last_bb = next((m["blackboard"] for m in reversed(msgs) if m.get("blackboard")), None)

render_3d_scene(user["character_gender"], phone_img_b64=last_img, walk_board=bool(last_bb))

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

if st.session_state.get("last_audio"):
    st.audio(st.session_state["last_audio"], format="audio/mp3", autoplay=True)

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
