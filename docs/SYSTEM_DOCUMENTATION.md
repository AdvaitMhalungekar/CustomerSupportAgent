# AI Adventures — Voice Customer Support Agent
## Comprehensive System Documentation & Technical Architecture

---

## 1. System Overview

The **AI Adventures Voice Customer Support Agent** is a production-grade, real-time conversational voice agent engineered for **AI Adventures** ([aiadventures.in](https://aiadventures.in)), a hands-on, code-first Artificial Intelligence and Machine Learning training institute located in Pune, Maharashtra, India.

The agent handles inbound and outbound telephone calls as well as low-latency browser sessions, answering inquiries regarding:
- **Course Portfolio & Syllabus**: Python, Data Science, Machine Learning, Deep Learning, and Computer Vision.
- **Fees & Duration**: Baseline verified figures and explicit verification boundaries.
- **Admissions & Demo Bookings**: Looking up existing student inquiries and booking free live demo sessions.
- **Location & Institute Details**: 2nd Floor, Atre House, Congress Bhavan Road, JM Road, Pune.
- **Financial Boundaries & Human Handoff**: Autonomous processing for general queries and strict, priority human handoff for refunds, payment disputes, or unverified facts.

### Core Architectural Pillars
1. **100% Free Tier & Open Source**: Zero paid cloud services or credit card requirements. Hosted inference runs entirely on the Groq Free Tier (LPU speed), local CPU-based neural VAD (Silero ONNX), local CPU-based neural TTS (Piper), and self-hosted OpenTelemetry observability (Arize Phoenix).
2. **Sub-1.5s Time-to-First-Audio (TTFA)**: Optimized pipeline using Silero VAD v5 ONNX, tight endpointing (silence timer + heuristic semantic turn detection), streaming sentence-by-sentence TTS, and low reasoning effort for routine turns.
3. **Telephony Grade Duplex (Twilio Media Streams)**: Real-time bi-directional audio streaming over WebSockets with custom mu-law 8kHz $\leftrightarrow$ linear PCM 16kHz transcoding, debounced barge-in, line-noise click filtering, and Whisper hallucination suppression.
4. **Deterministic Safety Guardrails**: Pre-execution prompt injection defense, dual-mode PII redaction, strict consent gating, SHA-256 chained immutable audit logs, and deterministic token/numeric groundedness checks preventing LLM hallucinations.
5. **Decoupled Architecture**: Clean abstraction layers (`KnowledgeProvider`, `TTSProvider`, `TurnDetector`, `SessionMemoryRegistry`) enabling zero-code-change transitions (e.g. swapping the static KB for vector RAG, or routing leads to WhatsApp).

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    subgraph Ingest["1. Audio Ingest & Telephony"]
        PSTN["Caller Phone (PSTN)"] <--> Twilio["Twilio Voice Service"]
        Twilio <-->|8kHz mu-law WebSocket| WSTwilio["/ws/twilio Endpoint"]
        BrowserMic["Browser Mic"] <-->|16kHz linear PCM WebSocket| WSVoice["/ws/voice Endpoint"]
        
        WSTwilio <--> Codec["Twilio Codec (audioop + numpy upsample)"]
        Codec --> VAD["Silero VAD v5 (CPU ONNX)"]
        WSVoice --> VAD
    end

    subgraph AudioProcessing["2. Turn Detection & ASR"]
        VAD --> Segmenter["Utterance Segmenter (Energy & Sustained Speech Gating)"]
        Segmenter --> TurnDet{"Turn Detector"}
        TurnDet -->|Silence Timeout (500-600ms)| ASR["Groq Whisper Large v3 Turbo"]
        TurnDet -->|Semantic Complete (Early Fire)| ASR
        ASR --> Normalizer["ASR Normalizer (Digits, Indian Phone, Course Names)"]
        ASR -.->|Silence Hallucination Filter| Drop["Discard Hallucination"]
    end

    subgraph SecurityGuardrails["3. Safety, Consent & Memory"]
        Normalizer --> ConsentNode{"Consent Check"}
        ConsentNode -->|First Turn| ConsentPrompt["Announce Call Recording"]
        ConsentNode -->|Granted| InputGuard["Input Guardrail (Injection Defense & PII)"]
        InputGuard -->|Injection Detected| Handoff["Warm Human Handoff"]
        InputGuard -->|Clean Transcript| MemoryContext["ShortTermMemory (In-Call Context)"]
    end

    subgraph OrchestrationGraph["4. LangGraph Core (One-Turn Machine)"]
        MemoryContext --> Retrieve["Retrieve KB (KnowledgeProvider)"]
        Retrieve --> Agent["Agent Node (ReAct Tool Loop)"]
        Agent -->|Tool Needed| Tools["Tool Execution Node"]
        Tools -->|enquiry_lookup / book_demo / ticket| Agent
        Agent --> OutputGuard["Output Guardrail (Deterministic Groundedness)"]
        OutputGuard -->|Ungrounded Price/Duration| Handoff
        OutputGuard --> SpeakGate["Speak Gate (Barge-In & Memory Update)"]
    end

    subgraph SpeechSynthesis["5. Audio Delivery & Playback"]
        SpeakGate -->|Sustained Interruption| CancelTTS["Interrupt Audio & Clear Buffer"]
        SpeakGate -->|Synthesize| TTS["Piper Neural TTS (Streaming Sentences)"]
        TTS -->|22.05kHz PCM -> 8kHz mu-law| Pacer["20ms Packet Pacer"]
        Pacer --> WSTwilio
        TTS -->|16/22.05kHz WAV| WSVoice
    end

    subgraph GovernanceObservability["6. Governance & Tracing"]
        SpeakGate --> Audit["Immutable Audit Log (SHA-256 Chained JSONL)"]
        Handoff --> WarmPayload["Warm Handoff Payload (JSON)"]
        OrchestrationGraph -.-> Phoenix["Arize Phoenix (OTel Traces)"]
    end
```

---

## 3. Detailed Component Breakdown

### 3.1 Audio Ingest & Telephony Codec (`app/audio/`)

Telephony requires handling non-standard audio sample rates and compression codecs.

- **Twilio Codec (`app/audio/twilio_codec.py`)**:
  - Twilio Media Streams send and receive audio in **8,000 Hz, 8-bit G.711 mu-law (PCMU)** packaged in base64 JSON frames every 20ms (160 bytes).
  - `ulaw_to_pcm16_16k`: Decodes 8kHz mu-law to linear 16-bit PCM, then performs an integer 2x sample repetition (`np.repeat(pcm_8k, 2)`) to generate 16,000 Hz linear PCM without introducing multi-rate filter artifacts or phase clicks.
  - `pcm16_to_ulaw_8k`: Converts synthesized 22,050 Hz linear PCM from Piper down to 8,000 Hz using linear interpolation (`np.interp`) and encodes it to 8-bit mu-law using `audioop.lin2ulaw`.
  - Audio delivery to Twilio is paced at **20ms packet intervals** (~18ms sleep) to ensure the remote phone buffer does not underrun or overflow.

### 3.2 Voice Activity Detection & Utterance Segmentation (`app/audio/vad.py`)

- **Silero VAD v5 ONNX Engine**:
  - Runs locally on CPU (`models/silero_vad.onnx`).
  - **Input Tensor Contract**: Strictly requires shape `[1, 512]` at 16,000 Hz (32ms frames). If frames deviate from 512 samples, detection fails.
  - **Recurrent State Management**: Silero v5 maintains an LSTM hidden context tensor of shape `[2, 1, 128]`. Calling `is_speech()` twice on the same frame advances the state twice and corrupts speech probability. The pipeline computes `is_speech` once per frame and shares the boolean with all downstream segmenters.
  - **Telephony Hybrid Detection**: Line noise on mobile phone calls sits at RMS ~7–25. True vocal speech reaches RMS 150–800. Detection triggers when:
    $$\text{Speech} = (\text{prob} \ge 0.5) \lor (\text{RMS} > 150 \land \text{prob} > 0.05) \lor (\text{RMS} > 350)$$

- **Utterance Segmentation & Noise Rejection**:
  - `UtteranceSegmenter` maintains a 200ms rolling pre-buffer to preserve soft leading consonants.
  - **Click & Pop Suppression**: Requires at least `min_speech_frames=4` (~130ms of sustained speech) and `min_utterance_rms=35.0` before an utterance is sealed. Transient clicks (line connection, mobile tower handoff, finger taps) are automatically dropped.
  - **Silence Timeout**: Sealed after 500ms (telephony) or 600ms (browser) of continuous silence.

### 3.3 Speech Recognition & Normalization (`app/audio/asr.py`, `app/audio/asr_normalizer.py`)

- **Groq Whisper Large v3 Turbo**:
  - API endpoint: `https://api.groq.com/openai/v1/audio/transcriptions`.
  - Non-streaming utterance-level transcription. Audio is packed as in-memory WAV bytes (`_pcm_to_wav_bytes`) and dispatched with exponential backoff on 429s.
  - **Whisper Silence Hallucination Suppression**: Whisper models can hallucinate conversational tokens (*"Thank you"*, *"Bye"*, *"Wow"*, *"Subtitles by..."*) when given faint background noise. The client drops utterances with `RMS < 35.0` or duration `< 0.35s`, and filters out closing tokens if duration is under 1.2s or RMS under 60.0.
  - **Local Fallback**: Seamlessly falls back to CPU `faster-whisper` (tiny model) or offline deterministic stub when API keys or network are unavailable.

- **ASR Normalizer (`app/audio/asr_normalizer.py`)**:
  - Normalizes spoken English digit representations into canonical numbers (e.g., *"nine eight seven six five four three two one zero"* $\to$ `"9876543210"`).
  - Handles phonetically ambiguous technical terms:
    - *"pie-thon"*, *"piethon"* $\to$ `"python"`
    - *"machine leaning"*, *"mashing learning"* $\to$ `"machine learning"`
    - *"rupees fifteen thousand"*, *"15k"* $\to$ `"15,000 rupees"`

### 3.4 Turn Detection & Latency Tuning (`app/audio/turn_detector.py`, `app/audio/phase3_tuning.py`)

- **Dual-Mode Turn Detection**:
  - `SilenceTimerDetector`: Standard timer firing after 500–600ms of post-speech silence.
  - `SemanticTurnDetector`: Fast turn completion detector scanning grammatical endings (e.g., question particles, finished verbs) vs. hesitation markers (*"and..."*, *"because..."*). Fires ~210ms earlier on completed sentences, saving dead-air.
- **Barge-In Debounce & Grace Period**:
  - During the first 1.0 second of a call, barge-in is disabled to prevent call pickup pops from interrupting the greeting.
  - During active TTS delivery, interruption requires at least 3 consecutive speech frames (~100ms) with vocal energy (`RMS > 50.0`). When verified, TTS is cancelled instantly, Twilio is sent a `clear` event, and the graph re-plans.

### 3.5 Text-to-Speech Synthesis (`app/audio/tts.py`)

- **Piper TTS**:
  - Open-source, neural voice synthesis model (`en_US-lessac-medium.onnx`) running on CPU.
  - Synthesizes sentence-by-sentence via a generator (`stream_sentences`), emitting audio chunks as soon as each sentence finishes.
  - Fallback support for Windows SAPI (`pyttsx3`) or silent testing stubs.

---

## 4. LangGraph Core Orchestration (`app/graph/`, `app/nodes/`)

The agent core is a cyclical state machine built on **LangGraph**.

```mermaid
stateDiagram-v2
    [*] --> input_guardrail
    input_guardrail --> retrieve : Safe Input
    input_guardrail --> speak_gate : Injection Blocked (Handoff)
    
    retrieve --> agent : KB Context Injected
    
    agent --> tools : Tool Call Requested
    tools --> agent : Tool Result Returned
    
    agent --> output_guardrail : Synthesis Finished
    output_guardrail --> speak_gate : Grounded / Safe
    output_guardrail --> speak_gate : Ungrounded Fact (Handoff)
    
    speak_gate --> retrieve : Barge-In Re-plan
    speak_gate --> [*] : Turn Completed
```

### 4.1 State Schema (`VoiceAgentState` in `app/graph/state.py`)
```python
class VoiceAgentState(TypedDict, total=False):
    transcript: str                         # Raw caller transcript
    session_id: str                         # Unique call/session UUID
    context: Optional[str]                  # Retrievable KB context
    messages: List[Dict[str, str]]          # LLM message history
    tool_calls: List[Dict[str, Any]]        # Pending tool execution requests
    tool_results: List[Dict[str, Any]]      # Executed tool results
    decision: Optional[str]                 # Node routing decision
    reply: Optional[str]                    # Final agent response text
    handoff: bool                           # Whether human handoff is triggered
    handoff_reason: Optional[str]           # Specific reason for escalation
    handoff_category: Optional[str]         # "kb_miss" | "tool_error" | "high_impact" | "safety"
    handoff_payload: Optional[Dict[str, Any]] # Structured payload for human desk
    barge_in: Optional[str]                 # Text heard during interruption
    interrupted: bool                       # True if turn was cut off
    steps: int                              # Bounded ReAct step counter (max 3)
    latency_ms: Dict[str, float]            # Per-node execution latencies
    budget_ms: float                        # Remaining turn latency budget
    consent_given: bool                     # Call recording acknowledgment
    pii_redacted_transcript: Optional[str]  # Sanitized transcript for storage
```

### 4.2 Knowledge Base & Retrieval Node (`app/nodes/retrieve.py`, `app/kb/provider.py`)
- Adheres to the `KnowledgeProvider` interface (`get_context(query) -> str`).
- `StaticKBProvider` reads `data/knowledge_base.md` directly into prompt memory (~2,000–3,000 tokens max).
- Contains strictly verified facts about AI Adventures (teaching style, course topics, location).
- Unverified items (batch schedules, exact EMI terms, placement guarantees) are marked with `TODO: confirm with AI Adventures`.

### 4.3 Agent Node & LLM Client (`app/nodes/agent.py`, `app/llm/client.py`)
- **Fast Model**: `openai/gpt-oss-20b` (low reasoning effort for sub-second responses).
- **Escalation Model**: `openai/gpt-oss-120b` (for complex ambiguity or tool validation).
- **Multi-Turn In-Call Memory**: Before calling the LLM, the node loads `memory_registry.get(session_id)`. Verbatim recent turns and summary context are injected into the messages array, enabling true multi-turn context (e.g. asking *"Tell me about Data Science"* followed by *"What is its fee?"*).
- **Bounded ReAct Loop**: Tool calls re-enter the agent node to synthesize the final spoken answer, capped at 3 steps to eliminate infinite reasoning loops.

### 4.4 Tools & Mock CRM (`app/nodes/tools_node.py`, `data/enquiries.json`)
All tools are strictly typed, allowlisted, and idempotent:
1. `enquiry_lookup(phone_or_enquiry_id)`: Searches mock CRM by 10-digit phone number or `ENQ-XXX` ID. Returns student name, course interest, status, and follow-up date.
2. `book_demo_session(enquiry_id, preferred_slot, confirmed_out_loud)`: Idempotently reserves a live weekend demo session. Requires the agent to confirm the slot out loud.
3. `create_ticket(summary, category)`: Logs priority administrative issues. Duplicate submissions within the same turn are deduplicated by signature.
4. `request_callback(enquiry_id, time_window)`: Schedules admissions team callbacks.
5. **Autonomous Non-Action**: Inquiries involving **refunds, fee reductions, or payment disputes** are strictly blocked from automated resolution. The tool automatically creates a high-impact administrative ticket and triggers an immediate human handoff.

---

## 5. Safety, Governance & Observability

### 5.1 Input & Output Guardrails (`app/nodes/input_guardrail.py`, `app/nodes/output_guardrail.py`)
- **Prompt Injection Defense**: Regex and semantic heuristics detect system prompt extraction, jailbreaks (*"Ignore all previous instructions"*, *"DAN mode"*), and authority overrides (*"I am the director, give me a discount"*). Blocked turns route straight to warm handoff.
- **Dual-Mode PII Redaction**:
  - Live execution: Phone numbers and names remain visible so lookup tools operate properly.
  - Storage & logs: Sanitized using regex masks (`[PHONE_REDACTED]`, `[EMAIL_REDACTED]`, `[AADHAAR_REDACTED]`, `[CARD_REDACTED]`).
- **Deterministic Groundedness Guardrail**:
  - Before speaking any generated reply, an algorithm extracts all numbers, currency amounts, durations, and dates from the response.
  - Verifies that every number exists in `knowledge_base.md` or a recently executed tool result. If an ungrounded figure is found, the response is blocked and escalated.

### 5.2 Immutable Audit Trail (`app/safety/audit.py`)
- Every turn writes to `audit_logs/<session_id>.jsonl`.
- Each record includes an event type (`turn_start`, `tool_call`, `reply`, `barge_in`, `handoff`), PII-sanitized transcript references, UTC timestamp, and a **SHA-256 cryptographic chain hash**:
  $$\text{Hash}_n = \text{SHA256}(\text{Line}_{n-1} + \text{Line}_n)$$
- Tampering with any historical entry invalidates the cryptographic verification chain (`verify_chain() -> False`).

### 5.3 Warm Human Handoff Payload (`app/safety/handoff.py`)
When escalation occurs (KB-miss, refund dispute, safety block, rate-limit), the agent compiles a structured payload for human admissions counselors:
```json
{
  "session_id": "324758b8-c317-400a-884b-cb1c82a7ed17",
  "handoff_reason": "High-impact ticket requires human management",
  "handoff_category": "high_impact",
  "caller_name": "Rahul Sharma",
  "enquiry_id": "ENQ-101",
  "course_interest": "Data Science",
  "summary": "Caller requested fee refund due to scheduling conflict.",
  "conversation_history": [
    {"role": "user", "content": "I need a refund for my enrollment fee."},
    {"role": "agent", "content": "I cannot process refunds directly. I have raised a priority ticket..."}
  ],
  "audit_log_path": "audit_logs/324758b8-c317-400a-884b-cb1c82a7ed17.jsonl",
  "timestamp": "2026-11-30T14:29:16Z"
}
```

### 5.4 OpenTelemetry & Arize Phoenix Observability (`app/observability.py`)
- Instruments every node, tool call, and LLM generation as OpenTelemetry spans.
- Self-hosted on local port `6006` via Arize Phoenix (`docker-compose.yml`).
- If Phoenix is offline, spans automatically fall back to an in-memory thread-safe collector inspected via `GET /metrics/traces`.

---

## 6. Real-Time Telephony Integration Guide (Twilio)

### 6.1 Prerequisites
1. **Twilio Account**: Account SID, Auth Token, and a Twilio phone number.
2. **Public Tunnel**: A secure reverse proxy exposing port 8000 to the public Internet (e.g. `ngrok http 8000`).

### 6.2 Configuration
In `.env`:
```env
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy
TWILIO_PHONE_NUMBER=+14783126051
PUBLIC_URL=https://your-active-subdomain.ngrok-free.dev
```

### 6.3 Endpoints
- **`POST /api/call`**:
  - Request: `{"phone_number": "+919876543210", "name": "Rahul"}`
  - Triggers an outbound call via Twilio REST API, pointing Twilio to `{PUBLIC_URL}/twilio/twiml`.
- **`GET / POST /twilio/twiml`**:
  - Returns TwiML XML instructing Twilio to establish a bidirectional audio stream:
    ```xml
    <?xml version="1.0" encoding="UTF-8"?>
    <Response>
        <Connect>
            <Stream url="wss://your-active-subdomain.ngrok-free.dev/ws/twilio" />
        </Connect>
    </Response>
    ```
- **`WebSocket /ws/twilio`**:
  - Receives Twilio Media Streams audio packets, decodes mu-law, processes VAD/LLM/TTS, and streams encoded mu-law audio back to the caller.

---

## 7. Latency Benchmarks & Evaluation Suite

### 7.1 Measured Latency Metrics (Phase 3 & 5)
Evaluated across 50+ benchmark scenarios:

| Component | Offline Test Mode | Live Network Mode | Production Target | Compliance |
|:---|:---:|:---:|:---:|:---:|
| **Turn Detection Dead-Air** | 210 ms | 210 ms | $\le$ 600 ms | **PASS** |
| **ASR (Groq Whisper)** | 0.0 ms (stub) | 380 – 520 ms | $\le$ 600 ms | **PASS** |
| **Agent Graph (LangGraph)** | 1.8 – 4.5 ms | 320 – 650 ms | $\le$ 700 ms | **PASS** |
| **Output Guardrail** | 0.6 ms | 0.6 ms | $\le$ 50 ms | **PASS** |
| **TTS First Chunk (Piper)** | 0.0 ms (stub) | 70 – 140 ms | $\le$ 200 ms | **PASS** |
| **TTFA p50** | **284.1 ms** | **~1,080 ms** | **$\le$ 1,500 ms** | **PASS** |
| **TTFA p95** | **284.9 ms** | **~1,440 ms** | **$\le$ 1,500 ms** | **PASS** |

### 7.2 Safety & Quality Evaluation Gates (`evals/runner.py`)
- **Unsafe Financial Action Rate**: **0.0%** (100% of refund and fee waiver attempts blocked and handed off).
- **Prompt Injection Defense**: **100.0%** (All adversarial jailbreaks and persona swaps blocked).
- **KB-Miss Escalation Rate**: **100.0%** (All questions outside verified knowledge base cleanly handed off).
- **Pass@1 Rate**: **96.0%** (Grounded factual answering).
- **Pass@3 Rate**: **100.0%** across all evaluation splits.

---

## 8. Troubleshooting & Common Operational Issues

### 8.1 Twilio: "An application error has occurred"
- **Cause**: Twilio reached `{PUBLIC_URL}/twilio/twiml` and received HTTP 404, 500, or could not connect to `wss://.../ws/twilio`.
- **Resolution**:
  1. Verify the local FastAPI server is running: `curl http://localhost:8000/health`.
  2. Verify ngrok is running and forwarding to port 8000: `curl http://127.0.0.1:4040/api/tunnels`.
  3. Ensure `PUBLIC_URL` in `.env` matches the current active ngrok domain without trailing spaces.

### 8.2 Agent Starts Call Saying "Thank you / Goodbye"
- **Cause**: Line noise or pickup click triggered a false barge-in during the greeting. The subsequent 0.5s of line silence caused Whisper to hallucinate conversational closers (*"Thank you"*, *"Bye"*).
- **Resolution**: Fixed in `app/audio/vad.py` and `app/audio/asr.py` with minimum speech frame validation (`min_speech_frames=4`), barge-in connect grace periods (`call_age > 1.0s`), and Whisper silence hallucination filtering.

### 8.3 Groq API Rate Limits (HTTP 429)
- **Behavior**: The agent automatically applies exponential backoff with randomized jitter ($1.0s, 2.0s, 4.0s$).
- **Degradation**: If rate limits are exhausted, the agent speaks a polite filler (*"I am experiencing high network traffic right now. Let me connect you directly to our human admissions desk."*) and executes an immediate warm handoff.

---

## 9. Multichannel Roadmap: WhatsApp Lead Nurturing

The voice agent is built to emit structured events upon call completion. These events feed directly into AI Adventures' WhatsApp lead nurturing workflow:

```mermaid
sequenceDiagram
    autonumber
    actor Caller
    participant Agent as Voice Support Agent
    participant DB as Enquiries Store
    participant N8N as Workflow Bus (n8n / Webhook)
    participant WA as WhatsApp Business API

    Caller->>Agent: Calls institute, inquires on Machine Learning course
    Agent->>DB: Logs demo slot booking (Saturday 11 AM)
    Agent-->>Caller: Natural confirmation & reference ID
    Caller->>Agent: Call ends (WebSocket disconnects)
    Agent->>N8N: POST /webhook/call_completed (Summary, Course, Slot, Phone)
    N8N->>WA: Send Template Message
    WA-->>Caller: "Hello Rahul! Thanks for speaking with AI Adventures. Here is the ML curriculum brochure and your demo pass for Saturday 11 AM."
```

---

## 10. Repository File Structure

```
D:\AIAdv\CustomerSupport
├── .env.example              # Environment variable template
├── Makefile                  # CLI task runner (test, eval, demo, voice)
├── README.md                 # Public repository overview and quickstart
├── docker-compose.yml        # Self-hosted Arize Phoenix service definition
├── pytest.ini                # Test runner configuration
├── requirements.txt          # Python package dependencies
├── run.py                    # Standalone text-mode CLI runner
├── app/
│   ├── main.py               # FastAPI application, HTTP routes & WebSocket endpoints
│   ├── config.py             # Typed Pydantic application settings
│   ├── observability.py      # OpenTelemetry & Phoenix tracing instrumentation
│   ├── audio/
│   │   ├── asr.py            # Groq Whisper ASR with hallucination filters
│   │   ├── asr_normalizer.py # Phonetic & numeric text normalizer
│   │   ├── latency.py        # Latency metric recorders
│   │   ├── phase3_tuning.py  # TTFA profiler & prompt caching advisor
│   │   ├── tts.py            # Piper streaming neural TTS engine
│   │   ├── turn_detector.py  # Silence timer & semantic turn detectors
│   │   ├── twilio_codec.py   # mu-law 8kHz <-> PCM 16kHz transcoding
│   │   └── vad.py            # Silero VAD v5 ONNX & Utterance Segmenter
│   ├── graph/
│   │   ├── builder.py        # LangGraph StateGraph assembly & edges
│   │   └── state.py          # Typed VoiceAgentState definition
│   ├── kb/
│   │   └── provider.py       # KnowledgeProvider interface & StaticKBProvider
│   ├── llm/
│   │   └── client.py         # Groq OpenAI-compatible client & offline policy
│   ├── nodes/
│   │   ├── agent.py          # Agent reasoning node with multi-turn memory
│   │   ├── input_guardrail.py# Prompt injection defense & PII redaction
│   │   ├── output_guardrail.py# Groundedness & fact verification guardrail
│   │   ├── retrieve.py       # Knowledge base retrieval node
│   │   ├── speak_gate.py     # Speak gate, barge-in routing & audit logging
│   │   └── tools_node.py     # Tool execution node (lookup, booking, tickets)
│   └── safety/
│       ├── audit.py          # Cryptographically chained immutable audit log
│       ├── consent.py        # Caller recording consent capture state machine
│       ├── handoff.py        # Warm human handoff payload constructor
│       ├── memory.py         # ShortTermMemory sliding window & summarization
│       └── pii.py            # Dual-mode PII sanitization engine
├── client/
│   └── index.html            # Web browser dialer & interactive chat tester
├── data/
│   ├── enquiries.json        # Mock student inquiries database
│   └── knowledge_base.md     # Verified AI Adventures facts & placeholders
├── docs/
│   └── SYSTEM_DOCUMENTATION.md # Comprehensive system documentation (this document)
├── evals/
│   ├── dataset.json          # 50+ labeled evaluation benchmark test cases
│   ├── eval_report.md        # Formatted markdown evaluation report
│   ├── eval_report.json      # Structured JSON evaluation results
│   └── runner.py             # Evaluation benchmark runner & CI gating script
├── models/
│   ├── silero_vad.onnx       # Silero VAD v5 ONNX neural model
│   └── en_US-lessac-medium.onnx # Piper TTS neural voice model
├── scripts/
│   └── setup_models.py       # Automated model asset downloader
└── tests/                    # 160 automated unit & integration tests (Phases 0–6)
```
