// Netlify Function backend for AI Chat Studio (supports SSE streaming & Structured JSON)

const PROVIDERS = {
  groq: {
    display_name: "Groq (Fastest Free)",
    env_var: "GROQ_API_KEY",
    base_url: "https://api.groq.com/openai/v1",
    key_url: "https://console.groq.com/keys",
    supports_stream_usage: true,
    models: {
      "openai/gpt-oss-20b": [0.075, 0.3],
      "openai/gpt-oss-120b": [0.15, 0.6],
      "llama-3.3-70b-versatile": [0.59, 0.79],
      "llama-3.1-8b-instant": [0.05, 0.08],
    },
  },
  gemini: {
    display_name: "Google Gemini (Free)",
    env_var: "GEMINI_API_KEY",
    base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
    key_url: "https://aistudio.google.com/apikey",
    supports_stream_usage: false,
    models: {
      "gemini-3.8-flash": [0.3, 2.5],
      "gemini-3.5-flash-lite": [0.1, 0.4],
    },
  },
  openai: {
    display_name: "OpenAI",
    env_var: "OPENAI_API_KEY",
    base_url: "https://api.openai.com/v1",
    key_url: "https://platform.openai.com/api-keys",
    supports_stream_usage: true,
    models: {
      "gpt-5.4-mini": [0.4, 1.6],
      "gpt-4o-mini": [0.15, 0.6],
    },
  },
};

const DEFAULT_SYSTEM =
  "You are a helpful, clear, and concise AI assistant. Provide accurate explanations and practical examples when useful.";

const STRUCTURED_ADDENDUM = `

Respond ONLY with a valid JSON object matching this exact schema (no markdown fences, no extra prose):
{
  "summary": "one-sentence TL;DR",
  "answer": "clear detailed answer",
  "key_points": ["point 1", "point 2"],
  "follow_up_questions": ["question 1", "question 2"],
  "confidence": "high" | "medium" | "low"
}`;

function detectProvider(key) {
  const k = (key || "").trim();
  if (k.startsWith("gsk_")) return "groq";
  if (k.startsWith("AIza")) return "gemini";
  if (k.startsWith("sk-")) return "openai";
  return null;
}

function getEnvKey(provKey) {
  const val = (process.env[PROVIDERS[provKey].env_var] || "").trim();
  return val && !val.startsWith("your_") ? val : "";
}

function estTokens(text) {
  return text ? Math.max(1, Math.ceil(text.length / 4)) : 0;
}

function estCost(provKey, model, pTok, cTok) {
  const pair = PROVIDERS[provKey]?.models?.[model];
  if (!pair) return 0;
  return (pTok / 1_000_000) * pair[0] + (cTok / 1_000_000) * pair[1];
}

function extractJsonObject(raw) {
  const text = (raw || "").trim();
  const fence = text.match(/```(?:json)?\s*(\{[\s\S]*\})\s*```/);
  const candidate = fence ? fence[1] : text;
  try {
    const obj = JSON.parse(candidate);
    if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
  } catch {
    const s = candidate.indexOf("{");
    const e = candidate.lastIndexOf("}");
    if (s !== -1 && e > s) {
      try {
        const obj = JSON.parse(candidate.slice(s, e + 1));
        if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
      } catch {
        return null;
      }
    }
  }
  return null;
}

function validateStructured(obj) {
  if (!obj || typeof obj.summary !== "string" || typeof obj.answer !== "string") return null;
  return {
    summary: obj.summary,
    answer: obj.answer,
    key_points: Array.isArray(obj.key_points) ? obj.key_points.map(String) : [],
    follow_up_questions: Array.isArray(obj.follow_up_questions)
      ? obj.follow_up_questions.map(String)
      : [],
    confidence: ["low", "medium", "high"].includes(obj.confidence) ? obj.confidence : "high",
  };
}

async function listLiveModels(provKey, apiKey) {
  const prov = PROVIDERS[provKey];
  const res = await fetch(`${prov.base_url}/models`, {
    headers: { Authorization: `Bearer ${apiKey}` },
  });
  if (!res.ok) return [];
  const data = await res.json();
  const skip = [
    "embedding", "embed", "tts", "whisper", "audio", "transcribe",
    "image", "imagen", "veo", "moderation", "guard", "safeguard",
    "aqa", "sora", "realtime", "compound", "playai", "orpheus",
  ];
  const ids = [];
  for (const item of data.data || []) {
    const clean = String(item.id || "").trim().replace(/^models\//, "");
    const low = clean.toLowerCase();
    if (!clean || skip.some((t) => low.includes(t))) continue;
    if (provKey === "gemini" && !low.startsWith("gemini")) continue;
    if (provKey === "openai" && !/^(gpt|o1|o3|o4)/.test(low)) continue;
    if (!ids.includes(clean)) ids.push(clean);
  }
  const preferred = Object.keys(prov.models).filter((m) => ids.includes(m));
  return [...preferred, ...ids.filter((m) => !preferred.includes(m)).sort()];
}

async function callUpstream(provKey, apiKey, payload, structuredMode) {
  const url = `${PROVIDERS[provKey].base_url}/chat/completions`;
  const send = (body) =>
    fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(body),
    });

  let modelUsed = payload.model;
  let res = await send(payload);
  if (res.ok) return { res, modelUsed };

  const errBody = await res.text();
  const low = errBody.toLowerCase();

  if (res.status === 400 && structuredMode && low.includes("response_format")) {
    const retry = { ...payload };
    delete retry.response_format;
    res = await send(retry);
    if (res.ok) return { res, modelUsed };
  }
  if (res.status === 400 && low.includes("max_tokens") && low.includes("max_completion_tokens")) {
    const retry = { ...payload, max_completion_tokens: payload.max_tokens };
    delete retry.max_tokens;
    res = await send(retry);
    if (res.ok) return { res, modelUsed };
  }
  if (res.status === 400 && low.includes("stream_options")) {
    const retry = { ...payload };
    delete retry.stream_options;
    res = await send(retry);
    if (res.ok) return { res, modelUsed };
  }
  if (res.status === 404) {
    const live = await listLiveModels(provKey, apiKey);
    const fallback = live.find((m) => m !== modelUsed);
    if (fallback) {
      modelUsed = fallback;
      res = await send({ ...payload, model: fallback });
      if (res.ok) return { res, modelUsed };
    }
  }
  throw new Error(`${PROVIDERS[provKey].display_name} HTTP ${res.status}: ${errBody.slice(0, 300)}`);
}

function jsonResp(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function sseLine(obj) {
  return `data: ${JSON.stringify(obj)}\n\n`;
}

export default async (request) => {
  if (request.method === "GET") {
    const configured = Object.fromEntries(
      Object.keys(PROVIDERS).map((k) => [k, Boolean(getEnvKey(k))])
    );
    const default_provider = Object.keys(configured).find((k) => configured[k]) || "groq";
    return jsonResp({
      status: "ok",
      configured_providers: configured,
      default_provider,
      providers: Object.fromEntries(
        Object.entries(PROVIDERS).map(([k, p]) => [
          k,
          {
            display_name: p.display_name,
            env_var: p.env_var,
            key_url: p.key_url,
            models: Object.keys(p.models),
          },
        ])
      ),
    });
  }

  if (request.method !== "POST") {
    return jsonResp({ error: "Method not allowed" }, 405);
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return jsonResp({ error: "Invalid JSON body." }, 400);
  }

  const msgs = Array.isArray(body.messages) ? body.messages : [];
  const lastMsg = msgs[msgs.length - 1]?.content?.trim() || "";
  if (!lastMsg) {
    return jsonResp({ error: "Please enter a non-empty message." }, 400);
  }

  const overrideKey = String(body.api_key || "").trim();
  const detected = detectProvider(overrideKey);
  const provKey = detected || (PROVIDERS[body.provider] ? body.provider : "groq");
  const prov = PROVIDERS[provKey];
  const apiKey = overrideKey || getEnvKey(provKey);
  let modelName = String(body.model || "").trim() || Object.keys(prov.models)[0];
  if (detected && detected !== body.provider && !prov.models[modelName]) {
    modelName = Object.keys(prov.models)[0];
  }

  const structuredMode = Boolean(body.structured_mode);
  const useStream = Boolean(body.stream) && !structuredMode;

  // Demo Mode fallback
  if (body.demo_mode || !apiKey) {
    const notice = !apiKey && !body.demo_mode ? "No API key configured — showing Demo Mode." : "";
    if (structuredMode) {
      const s = {
        summary: `Demo preview response for: ${lastMsg.slice(0, 70)}`,
        answer:
          "You're viewing **Demo Mode**. Add a free **Groq** (`gsk_...`) or **Gemini** (`AIza...`) key in the sidebar (or in Netlify Environment Variables) for live replies!",
        key_points: [
          "Groq gives instant streaming replies on a free tier.",
          "Structured JSON mode validates every reply against a schema.",
          "API keys pasted in the sidebar are never stored on the server.",
        ],
        follow_up_questions: [
          "How do I add GROQ_API_KEY in Netlify?",
          "How does streaming reduce delay?",
        ],
        confidence: "high",
      };
      const content = JSON.stringify(s, null, 2);
      const pTok = estTokens(lastMsg) + 20;
      const cTok = estTokens(content);
      return jsonResp({
        content,
        structured: s,
        meta: {
          prompt_tokens: pTok,
          completion_tokens: cTok,
          total_tokens: pTok + cTok,
          cost_usd: 0,
          model_used: "demo",
          provider_used: prov.display_name,
          estimated: true,
          is_demo: true,
          notice,
        },
      });
    }

    const demoText =
      `**[Demo Mode]** I received: *"${lastMsg}"*\n\n` +
      "For **instant live replies**, get a free **Groq API key** at `console.groq.com/keys`, " +
      "paste it in the sidebar, or set `GROQ_API_KEY` in **Netlify → Site configuration → Environment variables**.";
    const pTok = estTokens(lastMsg) + 20;
    const cTok = estTokens(demoText);
    const meta = {
      prompt_tokens: pTok,
      completion_tokens: cTok,
      total_tokens: pTok + cTok,
      cost_usd: 0,
      model_used: "demo",
      provider_used: prov.display_name,
      estimated: true,
      is_demo: true,
      notice,
    };

    if (useStream) {
      const encoder = new TextEncoder();
      const stream = new ReadableStream({
        start(controller) {
          for (const word of demoText.split(" ")) {
            controller.enqueue(encoder.encode(sseLine({ delta: word + " " })));
          }
          controller.enqueue(encoder.encode(sseLine({ done: true, meta })));
          controller.close();
        },
      });
      return new Response(stream, {
        headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
      });
    }
    return jsonResp({ content: demoText, structured: null, meta });
  }

  // Build trimmed system/user/assistant messages
  const maxHist = Math.max(2, Math.min(30, Number(body.max_history_messages) || 12));
  const sysText =
    String(body.system_instruction || "").trim() || DEFAULT_SYSTEM;
  const apiMessages = [
    { role: "system", content: structuredMode ? sysText + STRUCTURED_ADDENDUM : sysText },
    ...msgs
      .slice(-maxHist)
      .filter((m) => (m.role === "user" || m.role === "assistant") && String(m.content || "").trim())
      .map((m) => ({ role: m.role, content: String(m.content).trim() })),
  ];

  const payload = {
    model: modelName,
    messages: apiMessages,
    temperature: Math.max(0, Math.min(1.5, Number(body.temperature ?? 0.7))),
    max_tokens: Math.max(64, Math.min(2048, Number(body.max_tokens) || 512)),
    ...(structuredMode ? { response_format: { type: "json_object" } } : {}),
    ...(useStream ? { stream: true } : {}),
    ...(useStream && prov.supports_stream_usage ? { stream_options: { include_usage: true } } : {}),
  };

  let upstream;
  let modelUsed = modelName;
  try {
    const out = await callUpstream(provKey, apiKey, payload, structuredMode);
    upstream = out.res;
    modelUsed = out.modelUsed;
  } catch (err) {
    return jsonResp({ error: err.message }, 502);
  }

  // Non-streaming (Structured JSON Mode)
  if (!useStream) {
    const data = await upstream.json();
    const raw = String(data.choices?.[0]?.message?.content || "").trim();
    if (!raw) return jsonResp({ error: "Model returned empty text. Try raising max_tokens." }, 502);

    const parsed = structuredMode ? validateStructured(extractJsonObject(raw)) : null;
    const usage = data.usage;
    const pTok = usage?.total_tokens
      ? Number(usage.prompt_tokens || 0)
      : estTokens(apiMessages.map((m) => m.content).join(" "));
    const cTok = usage?.total_tokens ? Number(usage.completion_tokens || 0) : estTokens(raw);
    const tTok = usage?.total_tokens ? Number(usage.total_tokens) : pTok + cTok;
    return jsonResp({
      content: parsed ? JSON.stringify(parsed, null, 2) : raw,
      structured: parsed,
      meta: {
        prompt_tokens: pTok,
        completion_tokens: cTok,
        total_tokens: tTok,
        cost_usd: estCost(provKey, modelUsed, pTok, cTok),
        model_used: modelUsed,
        provider_used: prov.display_name,
        estimated: !usage?.total_tokens,
        is_demo: false,
      },
    });
  }

  // Real-time SSE streaming passthrough
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const promptText = apiMessages.map((m) => m.content).join(" ");

  const stream = new ReadableStream({
    async start(controller) {
      const reader = upstream.body.getReader();
      let buf = "";
      let full = "";
      let usage = null;
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const dataStr = line.slice(5).trim();
            if (dataStr === "[DONE]") continue;
            let evt;
            try {
              evt = JSON.parse(dataStr);
            } catch {
              continue;
            }
            if (evt.usage) usage = evt.usage;
            const delta = evt.choices?.[0]?.delta?.content;
            if (delta) {
              full += delta;
              controller.enqueue(encoder.encode(sseLine({ delta })));
            }
          }
        }
        const pTok = usage?.total_tokens ? Number(usage.prompt_tokens || 0) : estTokens(promptText);
        const cTok = usage?.total_tokens ? Number(usage.completion_tokens || 0) : estTokens(full);
        const tTok = usage?.total_tokens ? Number(usage.total_tokens) : pTok + cTok;
        controller.enqueue(
          encoder.encode(
            sseLine({
              done: true,
              meta: {
                prompt_tokens: pTok,
                completion_tokens: cTok,
                total_tokens: tTok,
                cost_usd: estCost(provKey, modelUsed, pTok, cTok),
                model_used: modelUsed,
                provider_used: prov.display_name,
                estimated: !usage?.total_tokens,
                is_demo: false,
              },
            })
          )
        );
      } catch (err) {
        controller.enqueue(encoder.encode(sseLine({ error: `Stream error: ${err.message}` })));
      } finally {
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
  });
};
