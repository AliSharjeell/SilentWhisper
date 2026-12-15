import { Button } from "glisse"
import { Check, Circle, CircleAlert, Download, LoaderCircle, ShieldCheck, Zap } from "lucide-react"
import logoUrl from "../docs/logo.png"
import type { Session } from "./engine"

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

export function Onboarding({ session: s }: { session: Session }) {
  const e = s.engine
  const total = e.downloadTotal || 570_074_673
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
      title: `3. Silent Whisper v1 models (~${mb(total)} MB)`,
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
        <img className="onboarding-logo" src={logoUrl} alt="Silent Whisper" width={64} height={64} />
        <h2>Set up Silent Whisper</h2>
        <p className="onboarding-sub">
          Everything installs automatically — no Python or terminal setup needed. Runs 100% locally
          on your CPU with zero cloud calls.
        </p>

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
          <Button icon={<Download size={16} />} onClick={() => s.installModels()}>
            {e.onboardingError ? "Retry setup" : "Install & Download Models"}
          </Button>
        )}

        <div className="onboarding-meta">
          <span>
            <ShieldCheck size={14} /> SHA-256 verified · {e.repo || "alisharjeell/silent-whisper-v1"}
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
