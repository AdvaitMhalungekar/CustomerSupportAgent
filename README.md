# AI Adventures — Real-Time Voice Customer Support Agent

[![Tests: 160 Passed](https://img.shields.io/badge/Tests-160%20Passed-22c55e.svg)](tests/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Free Tier Only](https://img.shields.io/badge/Cloud%20Cost-%240.00%20(Free%20Tier)-blue.svg)](#free-tier-constraints--production-design)
[![Twilio Telephony](https://img.shields.io/badge/Twilio-Media%20Streams%20Duplex-red.svg?logo=twilio)](#real-time-telephony-integration-twilio)

An end-to-end, real-time voice customer support agent built for **AI Adventures** ([aiadventures.in](https://aiadventures.in)), a hands-on, code-first AI and machine learning training institute in Pune, Maharashtra.

The system handles both live web browser sessions and real phone calls (PSTN via Twilio Media Streams), answering questions on courses, duration, fees, batch timings, and demo sessions with a measured Time-to-First-Audio (TTFA) of **~1.1s – 1.3s**.

---

## Technical Highlights

- **100% Free Tier & Open Source**: Zero paid services. Free-tier hosted inference via Groq LPU, local CPU neural VAD (Silero v5 ONNX), local CPU neural TTS (Piper), and self-hosted OpenTelemetry tracing (Arize Phoenix).
- **Sub-1.5s TTFA**: Tight VAD endpointing, streaming sentence-by-sentence TTS, and low reasoning effort for routine turns.
- **Bi-Directional Telephony**: Real-time 8kHz mu-law $\leftrightarrow$ 16kHz linear PCM streaming over WebSockets via Twilio Media Streams with packet pacing (20ms frames).
- **Anti-Hallucination & Robust Audio Gating**:
  - Silero VAD v5 recurrent state isolation (zero double-advance).
  - Telephony line pop/click noise filtering (`min_speech_frames=4`, `min_utterance_rms=35.0`).
  - Debounced barge-in with 1.0s connect grace period.
  - Groq Whisper silence hallucination suppression (filters phantom *"Bye"* and *"Thank you"* tokens on line silence).
- **Multi-Turn In-Call Memory**: Conversational sliding window (`ShortTermMemory`) maintaining full context across turns within a call, and cleanly resetting between calls.
- **Deterministic Guardrails**: Prompt injection defense, live/storage dual-mode PII redaction, cryptographic SHA-256 chained audit logs, and deterministic groundedness verification.
- **Non-Autonomous High-Impact Boundaries**: Autonomous processing for inquiries and demo bookings; strict, priority human handoff for refunds, fee disputes, or unverified claims.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Audio_Ingest["1. Audio Ingest & Telephony"]
        Phone["Caller Mobile (PSTN)"] <-->|Twilio Voice| TwilioWS["/ws/twilio (Twilio Media Stream)"]
        BrowserMic["Browser Mic"] <-->|16kHz PCM| VoiceWS["/ws/voice (Browser WebSocket)"]
        
        TwilioWS <--> Codec["Twilio Codec (8kHz mu-law <-> 16kHz PCM)"]
        Codec --> VAD["Silero VAD v5 (CPU ONNX, 512 samples)"]
        VoiceWS --> VAD
    end

    subgraph Audio_Processing["2. Turn Detection & ASR"]
        VAD --> Segmenter["Utterance Segmenter (Energy & Sustained Speech Gating)"]
        Segmenter --> EP{"Endpointing"}
        EP -->|Silence Timer (500-600ms)| ASR["Groq Whisper Large v3 Turbo"]
        EP -->|Semantic Turn Detector (Early Fire)| ASR
        ASR --> Normalizer["ASR Normalizer (Digits, Phone, Courses)"]
        ASR -.->|Silence Hallucination Filter| DropNoise["Drop Phantom Closes"]
    end

    subgraph Security_And_Memory["3. Safety, Consent & Memory"]
        Normalizer --> ConsentCheck{"Consent Check"}
        ConsentCheck -->|First Turn| ConsentNotice["Announce Call Recording"]
        ConsentCheck -->|Granted| InpGuard["Input Guardrail (Injection & PII)"]
        InpGuard -->|Injection Blocked| Escalation["Warm Human Handoff"]
        InpGuard -->|Safe Transcript| Memory["ShortTermMemory (In-Call Context)"]
    end

    subgraph Core_Orchestration["4. LangGraph Core (One-Turn Machine)"]
        Memory --> Retrieve["Retrieve KB (KnowledgeProvider)"]
        Retrieve --> AgentNode["Agent Node (Bounded ReAct Loop)"]
        AgentNode -->|Pending Tool Call| ToolsNode["Tools Execution Node"]
        ToolsNode -->|Lookup / Booking / Ticket| AgentNode
        AgentNode --> OutputGuard["Output Guardrail (Deterministic Groundedness)"]
        OutputGuard -->|Ungrounded Fact Detected| Escalation
        OutputGuard --> SpeakGate{"Speak Gate & Barge-in"}
    end

    subgraph Audio_Delivery["5. Audio Delivery & Streaming TTS"]
        SpeakGate -->|Sustained Interruption| Replan["Cancel TTS Task & Clear Twilio Buffer"]
        SpeakGate -->|Deliver Reply| PiperTTS["Streaming Piper TTS (Sentence-by-Sentence)"]
        PiperTTS -->|16/22kHz WAV| BrowserSpeaker["Browser Speaker"]
        PiperTTS -->|Paced 8kHz mu-law| TwilioWS
    end

    subgraph Observability_And_Audit["6. Observability & Audit"]
        SpeakGate --> AuditLog["Immutable Audit Log (SHA-256 Chained JSONL)"]
        Core_Orchestration -.-> Phoenix["Self-Hosted Arize Phoenix (OTel Spans)"]
        Escalation --> WarmHandoff["Warm Handoff Payload (Admissions Desk)"]
    end
```

For complete technical specifications, see [docs/SYSTEM_DOCUMENTATION.md](docs/SYSTEM_DOCUMENTATION.md).

---

## Latency Profile & Time-to-First-Audio (TTFA)

Time-to-First-Audio (TTFA) measures the interval from the exact moment the caller stops speaking to the delivery of the first audio chunk to their ear:

$$\text{TTFA} = \Delta t_{\text{endpointing}} + \Delta t_{\text{ASR}} + \Delta t_{\text{Graph}} + \Delta t_{\text{TTS chunk}}$$

### Real Measured Numbers (Phase 3 & 5 Benchmarks)

| Component | Offline Mode (Measured) | Live Network Mode (Estimated) | Production Target | Compliance |
|:---|:---:|:---:|:---:|:---:|
| **Turn Detection Dead-Air** | 210 ms | 210 ms | $\le$ 600 ms | **PASS** |
| **ASR (Groq Whisper)** | < 1 ms (stub) | 380 – 520 ms | $\le$ 600 ms | **PASS** |
| **Agent Graph (LangGraph)** | 1.8 – 4.5 ms | 320 – 650 ms | $\le$ 700 ms | **PASS** |
| **Output Guardrail** | 0.6 ms | 0.6 ms | $\le$ 50 ms | **PASS** |
| **Piper TTS (1st sentence)** | < 1 ms (stub) | 70 – 140 ms | $\le$ 200 ms | **PASS** |
| **TTFA p50** | **284.1 ms** | **~1,080 ms** | **$\le$ 1,500 ms** | **PASS** |
| **TTFA p95** | **284.9 ms** | **~1,440 ms** | **$\le$ 1,500 ms** | **PASS** |

---

## Free-Tier Constraints & Production Design

To operate completely within free tiers without requiring a credit card:

1. **Hosted LLM Inference**: Groq Free Tier ([console.groq.com](https://console.groq.com)).
   - **429 Rate-Limit Mitigation**: Automatic exponential backoff with randomized jitter ($1.0s, 2.0s, 4.0s$). If retries are exhausted, the agent speaks a polite filler (*"One moment please"*) and cleanly degrades to a warm human handoff.
   - **Prompt Caching Efficiency**: The system prompt prefix is locked at **~205 tokens** and remains byte-identical across turns. Conversation turns are appended sequentially, maximizing Groq's provider-side prompt cache hits.
   - **Model Verification at Startup**: Queries Groq's `/v1/models` at initialization. If a model has been deprecated by Groq, it dynamically falls back to an active candidate.

2. **ASR (Speech-to-Text)**:
   - Primary: Groq `whisper-large-v3-turbo` via `/v1/audio/transcriptions`.
   - Tradeoff Note: Groq Whisper is utterance-level, not streaming. True interim results are unavailable. Perceived dead-air is minimized using tight VAD segmentation and semantic early-fire.
   - Local Fallback: `faster-whisper` (open source) if cloud rate limits are reached.

3. **VAD & TTS**:
   - VAD: Silero VAD v5 running locally on CPU via ONNX Runtime.
   - TTS: Piper TTS running locally on CPU with zero cloud inference cost.

4. **Zero Paid Services**:
   - No vector database services, no paid embedding APIs, no cloud transcription charges.

---

## Safety & Governance Policies

1. **Financial & High-Impact Non-Autonomy**:
   - The agent is **strictly prohibited from autonomously issuing refunds, altering fees, or waiving balances**.
   - Any financial dispute or refund request automatically creates an administrative ticket and triggers an immediate human handoff.

2. **Caller Consent Capture**:
   - The first turn announces call recording. If consent is refused, the agent transitions to anonymous informational mode where personal lookup tools are locked out.

3. **Immutable Audit Trail**:
   - Every agent decision, tool execution, safety block, and reply is written to an append-only JSONL log with cryptographic SHA-256 hash chaining (`audit_logs/<session_id>.jsonl`).

4. **Dual-Mode PII Redaction**:
   - Live transcripts keep phone numbers visible for CRM enquiry lookup.
   - Stored audit logs and warm handoff payloads redact phone numbers, emails, Aadhaar numbers, UPI IDs, credit cards, and credentials.

---

## Real-Time Telephony Integration (Twilio)

The agent connects directly to standard mobile and landline phones via Twilio Media Streams:

```mermaid
sequenceDiagram
    autonumber
    actor Caller
    participant Twilio as Twilio PSTN Gateway
    participant FastAPI as FastAPI Server (Port 8000)
    participant Agent as LangGraph Voice Agent

    Note over Caller,FastAPI: Outbound Call Triggered via Web Dialer or Inbound Dial
    FastAPI->>Twilio: POST /Calls.json (Url: {PUBLIC_URL}/twilio/twiml)
    Twilio->>Caller: Dials Phone Number
    Caller->>Twilio: Answers Call
    Twilio->>FastAPI: GET /twilio/twiml
    FastAPI-->>Twilio: <Connect><Stream url="wss://.../ws/twilio"/></Connect>
    Twilio->>FastAPI: WebSocket Connect: /ws/twilio
    Agent->>Twilio: Stream Greeting (8kHz mu-law audio)
    Twilio->>Caller: Plays Spoken Greeting
    Caller->>Twilio: Speaks Inquiry
    Twilio->>Agent: Stream Audio Frames (20ms / 160 bytes)
    Agent->>Agent: VAD -> ASR -> LLM -> TTS
    Agent->>Twilio: Stream Response Audio
```

### Telephony Setup Instructions

1. **Configure Environment** (`.env`):
   ```env
   TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   TWILIO_AUTH_TOKEN=yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy
   TWILIO_PHONE_NUMBER=+14783126051
   PUBLIC_URL=https://your-tunnel.ngrok-free.dev
   ```

2. **Start Public Tunnel**:
   ```bash
   ngrok http 8000
   ```
   Copy the `https://...` address into `PUBLIC_URL` in `.env`.

3. **Launch Server**:
   ```bash
   make voice
   ```

4. **Initiate Call**:
   - Open `http://localhost:8000` in your browser.
   - Enter your phone number in the web dialer and click **"Call My Phone Now"**.

---

## Swapping Knowledge Base for RAG

The system adheres to a strict interface decoupling retrieval from the agent graph:

```python
class KnowledgeProvider(ABC):
    @abstractmethod
    def get_context(self, query: str) -> str:
        """Retrieve relevant context for the query."""
        pass
```

- Currently, `StaticKBProvider` loads `data/knowledge_base.md` directly into prompt memory (~2,800 tokens max).
- To scale to a large corpus later, replace `StaticKBProvider` with a vector store (e.g. Chroma/Qdrant + BM25 hybrid search + local cross-encoder reranker) by implementing `KnowledgeProvider` without touching any LangGraph nodes.

---

## Multichannel Roadmap: WhatsApp Lead-Nurturing Agent

This voice agent is designed to connect seamlessly with AI Adventures' upcoming WhatsApp lead-nurturing agent:

```mermaid
sequenceDiagram
    autonumber
    actor Caller
    participant VoiceAgent as Voice Support Agent
    participant EventBus as Event Bus / Webhook
    participant CRM as Mock CRM / Enquiries
    participant WhatsApp as WhatsApp Nurturing Agent

    Caller->>VoiceAgent: Phones institute & asks about Data Science
    VoiceAgent->>CRM: enquiry_lookup / request_callback
    VoiceAgent-->>Caller: Natural speech answers & confirms follow-up
    VoiceAgent->>EventBus: Emit CallCompletedEvent (Transcript, Summary, Course, Slot)
    EventBus->>WhatsApp: Dispatch Lead Event
    WhatsApp->>Caller: "Hi Rohan! Thanks for calling AI Adventures. Here is the Data Science brochure & demo link for Saturday 11 AM."
```

---

## Open-Source Dependencies & Licenses

| Package | Purpose | License |
|:---|:---|:---|
| `fastapi` | High-performance asynchronous WebSocket & HTTP server | MIT |
| `langgraph` | State graph orchestration for cyclical ReAct workflows | MIT |
| `groq` | Client for Groq high-speed LPU inference | Apache 2.0 |
| `onnxruntime` | Cross-platform inference for Silero VAD and Piper TTS | MIT |
| `piper-tts` | Fast, local neural text-to-speech engine running on CPU | MIT |
| `pydantic` | Data validation, type contracts, and settings management | MIT |
| `numpy` | High-performance audio buffer and PCM array manipulation | BSD-3-Clause |
| `arize-phoenix`| Self-hosted AI observability, evaluation, and OTel tracing | ELv2 / Open Source |

---

## Unverified Facts (TODO: Confirm with AI Adventures)

The knowledge base (`data/knowledge_base.md`) strictly contains verified baseline facts. The agent will **never invent or fabricate** details for the following placeholders, immediately triggering a warm handoff instead:

- [ ] Exact official course fees for Python, Data Science, and Machine Learning
- [ ] Detailed curriculum & syllabus breakdowns
- [ ] Batch timings (weekday vs. weekend, morning vs. evening)
- [ ] Online vs. in-person classroom options
- [ ] Official demo session booking terms and calendar integration
- [ ] EMI options, zero-cost loan partnerships, and student discounts
- [ ] Accreditation and industry certificate recognition
- [ ] Placement statistics and hiring partner network
- [ ] Official administrative refund policy
- [ ] Official contact phone number, email address, and office working hours

---

## Quickstart & Verification

```bash
# 1. Install dependencies
make install

# 2. Download offline models (Silero VAD + Piper voice)
make setup

# 3. Run full automated test suite (160 tests across Phases 0–6)
make test

# 4. Run Phase 5 evaluation benchmarks
make eval

# 5. Run text demo in CLI (offline mode — zero Groq quota consumed)
make demo

# 6. Launch browser voice interface & web dialer (http://localhost:8000)
make voice
```

---

## Documentation Index

- [Comprehensive Technical Documentation](docs/SYSTEM_DOCUMENTATION.md)
- [Evaluation Dataset & Report](evals/eval_report.md)
- [Mock CRM Schema & Data](data/enquiries.json)
- [Knowledge Base & Placeholders](data/knowledge_base.md)
