# ⚡ AI Chat Studio (Vercel Edition)

A fast, streaming **AI Chat Application** built with **Python (FastAPI serverless)** + a sleek single-page HTML/CSS/JS frontend, ready for **1-click deployment on Vercel**.

## ✨ Features
- **Instant SSE Streaming** responses (`Groq`, `Google Gemini`, `OpenAI`)
- **Smart API key auto-detection** (`gsk_...`, `AIza...`, `sk-...`) + built-in **Demo Mode**
- **Conversation memory** (`system` / `user` / `assistant`) + sliding-window history trimming
- **Custom instructions** with quick presets (*General Assistant*, *Python Tutor*, *Concise Summarizer*, *Code Reviewer*)
- **Structured JSON Mode** validated with **Pydantic** (`summary`, `answer`, `key_points`, `follow_up_questions`, `confidence`)
- **Robust error handling** with automatic HTTP 404 model fallback
- **Token & cost tracking** with session budget bar and JSON chat export

## 🚀 Deploy to Vercel
1. Import this repo in [vercel.com/new](https://vercel.com/new).
2. Under **Environment Variables**, add:
   - `GROQ_API_KEY` = your free Groq key (`https://console.groq.com/keys`)
   - *(Optional: `GEMINI_API_KEY` or `OPENAI_API_KEY`)*
3. Click **Deploy** — live in ~30 seconds!
