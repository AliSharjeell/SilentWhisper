import { Button } from "glisse"
import { CircleAlert, Download, LoaderCircle, ShieldCheck } from "lucide-react"
import logoUrl from "../docs/logo.png"
import type { Session } from "./engine"

function mb(bytes: number) {
  return (bytes / (1024 * 1024)).toFixed(0)
}

export function Onboarding({ session: s }: { session: Session }) {
  const e = s.engine
  const total = e.downloadTotal || 570_074_673
  const pct = Math.min(100, Math.max(0, e.downloadPct || 0))
  return (
    <div className="onboarding">
      <div className="onboarding-card">
        <img className="onboarding-logo" src={logoUrl} alt="Silent Whisper" width={72} height={72} />
        <h2>Set up Silent Whisper</h2>
        <p className="onboarding-sub">
          Download the local speech &amp; language models (~{mb(total)} MB) from HuggingFace so
          everything runs offline on your CPU with no microphone.
        </p>
        <div className="onboarding-meta">
          <span>
            <ShieldCheck size={15} /> SHA-256 verified · {e.repo || "alisharjeell/silent-whisper-v1"}
          </span>
        </div>
        {e.downloading ? (
          <div className="onboarding-progress">
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${Math.max(4, pct)}%` }} />
            </div>
            <div className="progress-info">
              <span>
                <LoaderCircle size={14} className="spin" /> {e.downloadFile || "Downloading models…"}
              </span>
              <strong>
                {e.downloadDone > 0 ? `${mb(e.downloadDone)} / ${mb(total)} MB · ` : ""}
                {pct}%
              </strong>
            </div>
          </div>
        ) : (
          <Button icon={<Download size={16} />} onClick={() => s.installModels()}>
            {e.onboardingError ? "Retry download" : "Download models"}
          </Button>
        )}
        {e.onboardingError && (
          <div className="onboarding-err">
            <CircleAlert size={15} /> {e.onboardingError}
          </div>
        )}
      </div>
    </div>
  )
}
