import { Button } from "glisse"
import { Check, Circle, CircleAlert, Download, LoaderCircle, ShieldCheck, Sparkles, Zap } from "lucide-react"
import { useState } from "react"
import logoUrl from "../docs/logo.png"
import { DEFAULT_MODELS, formatBytes, type ModelId, type Session } from "./engine"

function mb(bytes: number) {
  return (bytes / (1024 * 1024)).toFixed(0)
}

function speedLabel(bps: number) {
  if (!bps || bps < 1024) return ""
  return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`
}

function etaLabel(sec: number | null) {
  if (sec === null || sec <= 0) return ""
  if (sec < 60) return `~${sec}s left`
  const mins = Math.floor(sec / 60)
  const rem = sec % 60
  return `~${mins}m ${rem}s left`
}

type StepState = "done" | "active" | "pending"

const ONBOARDING_TIERS: {
  id: Extract<ModelId, "sw3-pro" | "sw3-flash">
  title: string
  badge: string
  meta: string
  detail: string
}[] = [
  {
    id: "sw3-pro",
    title: "Silent Whisper 3 Pro",
    badge: "Recommended",
    meta: "4.2% Whisper WER · Best for coding",
    detail: "Highest accuracy · ~1.07 GB",
  },
  {
    id: "sw3-flash",
    title: "Silent Whisper 3 Flash",
    badge: "Fast <1s",
    meta: "9.3% Whisper WER · 763 ms CPU",
    detail: "Lighter & faster · ~821 MB",
  },
]

export function Onboarding({ session: s }: { session: Session }) {
  const e = s.engine
  const [chosenModel, setChosenModel] = useState<"sw3-pro" | "sw3-flash">(
    e.modelId === "sw3-flash" ? "sw3-flash" : "sw3-pro",
  )

  const catalog = e.models.length > 0 ? e.models : DEFAULT_MODELS
  const activeTier = ONBOARDING_TIERS.find(t => t.id === chosenModel) || ONBOARDING_TIERS[0]
  const chosenMeta = catalog.find(m => m.id === chosenModel) || DEFAULT_MODELS[0]
  const expectedBytes = chosenMeta.missingBytes || chosenMeta.totalBytes
  const total = e.downloading && e.downloadTotal > 0 ? e.downloadTotal : expectedBytes
  const pct = Math.min(100, Math.max(0, e.downloadPct || 0))
  const stage = e.stage || "idle"

  const step1: StepState =
    !e.needsUv || stage === "python" || stage === "models" || stage === "loading"
      ? "done"
      : stage === "uv" && e.downloading
        ? "active"
        : "pending"

  const step2: StepState =
    !e.needsPython || stage === "models" || stage === "loading"
      ? "done"
      : stage === "python" && e.downloading
        ? "active"
        : "pending"

  const step3: StepState =
    stage === "loading"
      ? "done"
      : stage === "models" && e.downloading
        ? "active"
        : "pending"

  const steps: { title: string; detail: string; state: StepState }[] = [
    {
      title: "1. Runtime manager (uv)",
      detail:
        step1 === "done"
          ? "Ready"
          : step1 === "active"
            ? "Installing automatically via astral.sh/uv…"
            : "Auto-installed if not present",
      state: step1,
    },
    {
      title: "2. Local Python & ONNX engine",
      detail:
        step2 === "done"
          ? "Python 3.12 & vision runtime ready"
          : step2 === "active"
            ? e.downloadFile || "Setting up local Python 3.12…"
            : "Isolated in AppData (zero system changes)",
      state: step2,
    },
    {
      title: `3. ${activeTier.title} (~${formatBytes(total)})`,
      detail:
        step3 === "done"
          ? "Verified · starting AI engine…"
          : step3 === "active"
            ? e.downloadFile || "Pulling from HuggingFace…"
            : "6-stream parallel download · SHA-256 verified",
      state: step3,
    },
  ]

  const speed = speedLabel(e.downloadSpeed)
  const eta = etaLabel(e.downloadEta)

  return (
    <div className="onboarding">
      <div className="onboarding-card">
        <img className="onboarding-logo" src={logoUrl} alt="Silent Whisper" width={56} height={56} />
        <h2>Set up Silent Whisper 3</h2>
        <p className="onboarding-sub">
          Everything installs automatically — runs 100% locally on your CPU with zero cloud calls.
          Switch models anytime from the sidebar.
        </p>

        <div className="onboarding-models" role="radiogroup" aria-label="Choose Silent Whisper 3 model">
          {ONBOARDING_TIERS.map(tier => {
            const selected = chosenModel === tier.id
            const entry = catalog.find(m => m.id === tier.id)
            const sizeBytes = entry ? (entry.missingBytes || entry.totalBytes) : 0
            return (
              <button
                key={tier.id}
                type="button"
                role="radio"
                aria-checked={selected}
                disabled={e.downloading}
                className={"onboarding-tier" + (selected ? " selected" : "")}
                onClick={() => setChosenModel(tier.id)}
              >
                <div className="onboarding-tier-head">
                  <strong>{tier.id === "sw3-pro" ? "3 Pro" : "3 Flash"}</strong>
                  <span className={"model-badge" + (tier.id === "sw3-pro" ? " accent" : "")}>
                    {tier.id === "sw3-pro" ? <Sparkles size={11} /> : <Zap size={11} />}
                    {tier.badge}
                  </span>
                </div>
                <span className="onboarding-tier-meta">{tier.meta}</span>
                <small>{sizeBytes > 0 ? `~${formatBytes(sizeBytes)} download` : tier.detail}</small>
              </button>
            )
          })}
        </div>

        <ol className="onboarding-steps">
          {steps.map(step => (
            <li key={step.title} className={`step-${step.state}`}>
              <span className="step-icon">
                {step.state === "done" ? (
                  <Check size={14} />
                ) : step.state === "active" ? (
                  <LoaderCircle size={14} className="spin" />
                ) : (
                  <Circle size={12} />
                )}
              </span>
              <div className="step-copy">
                <strong>{step.title}</strong>
                <span>{step.detail}</span>
              </div>
            </li>
          ))}
        </ol>

        {e.downloading ? (
          <div className="onboarding-progress">
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${Math.max(4, pct)}%` }} />
            </div>
            <div className="progress-info">
              <span>
                {speed ? (
                  <>
                    <Zap size={13} /> {speed}
                    {eta ? ` · ${eta}` : ""}
                  </>
                ) : (
                  <>
                    <LoaderCircle size={13} className="spin" /> {e.downloadFile || "Installing…"}
                  </>
                )}
              </span>
              <strong>
                {stage === "models" && e.downloadDone > 0
                  ? `${mb(e.downloadDone)} / ${mb(total)} MB · `
                  : ""}
                {pct}%
              </strong>
            </div>
          </div>
        ) : (
          <Button icon={<Download size={16} />} onClick={() => s.installModels(chosenModel)}>
            {e.onboardingError ? "Retry setup" : `Install ${activeTier.title}`}
          </Button>
        )}

        <div className="onboarding-meta">
          <span>
            <ShieldCheck size={14} /> SHA-256 verified · {e.repo || "alisharjeell/SilentWhisper3"}
          </span>
        </div>

        {e.onboardingError && (
          <div className="onboarding-err">
            <CircleAlert size={15} /> {e.onboardingError}
          </div>
        )}
      </div>
    </div>
  )
}
