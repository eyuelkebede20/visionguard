# VisionGuard AI — Known Limitations

This document lists the known limitations of VisionGuard AI as of the 2026-12-13 technical audit (see `AUDIT_REPORT.md` for full findings, file:line evidence, and a prioritized remediation roadmap). It is written for anyone deciding how to deploy or rely on this system — operators, integrators, or reviewers assessing fitness for a given use case.

Limitations are grouped by category. Each item states what the limitation is and why it matters in practice.

---

## 1. Face Recognition — Accuracy & Reliability

- **No calibrated accuracy figures exist.** The recognition thresholds (`similarity_threshold=0.38`, `margin_threshold=0.05`, `vote_threshold=2` in `config/settings.yaml`) are fixed defaults with no FAR/FRR/ROC/EER measurement anywhere in this repository. The evaluation script (`tools/eval_recognition.py`) computes only pooled accuracy/miss counts on an ad hoc folder — it does not implement the threshold-sweep capability its own docstring claims. **Do not treat the 0.38 threshold as validated for your specific cameras, lighting, or population.**
- **No demographic/bias evaluation has ever been performed.** Accuracy across skin tone, age, gender, or lighting subgroups is completely unmeasured. This is a well-documented failure mode for face recognition systems generally, and nothing in this codebase mitigates or measures it. Treat recognition fairness across your actual user population as an open, unverified question.
- **The false-accept safeguard weakens with small enrollment populations.** The margin-based ambiguity check (comparing the best match to the runner-up) is skipped entirely when fewer than two identities are enrolled — exactly the condition present during early rollout or small deployments.
- **The system cannot distinguish "confident non-match" from "ambiguous, low-confidence match."** Both collapse to the same UNKNOWN result internally and in the UI. A human reviewing a security alert or recognition log cannot tell these two very different situations apart.
- **LBPH fallback is materially weaker than the default backend.** If the SFace/YuNet ONNX models are ever missing or fail to load, the system silently falls back to LBPH (a decades-old, lighting/pose-sensitive algorithm), using an incompatible confidence scale that is presented through the same UI with no indication of which backend produced a given result.
- **No evaluation exists for occlusion, angle, masks, glasses, or facial hair beyond what the underlying SFace/YuNet models provide out of the box.** No deployment-specific testing against these conditions has been performed.

## 2. Liveness / Anti-Spoofing

- **"Anti-spoofing" is a heuristic, not certified liveness detection.** It scores image sharpness, frequency content, glare, and motion jitter — not depth, blink, or challenge-response. A high-quality, non-glossy, glare-free printed photograph or a carefully-presented screen replay could plausibly pass this check. Do not treat a passed anti-spoofing check as proof of a live human being present.
- **It is unconfirmed whether this check is actually load-bearing for automated decisions** (e.g., auto-marking attendance, auto-dismissing a security alert) versus merely advisory. Treat any unreviewed, automated consequence of a recognition match as a presentation-attack risk until this is verified in your deployment.

## 3. Data & Storage

- **Backups do not include biometric files.** The backup process only covers the SQL database — enrolled face photos (`face_database/`) and the LBPH model/label files are never backed up. A disaster-recovery restore will bring back employee records that point at photos no longer on disk, breaking recognition until those files are separately recovered.
- **Migrating from SQLite to PostgreSQL silently drops all face embeddings and the occupancy restart checkpoint.** The migration script's table list omits the embedding gallery and checkpoint state entirely, with no error or warning. Recognition will fall back to an empty gallery / LBPH-only after such a migration unless an operator notices and manually rebuilds it.
- **No database-level protection against enrolling the same person twice under different identities.** Duplicate-person detection relies on case-insensitive name matching in one enrollment code path; nothing compares a new face's embedding against the existing gallery, and the edge-sync enrollment path has no name-based check either.
- **Referential integrity between tables is convention-only.** Foreign key constraints are not actually declared on any table despite the database being configured to enforce them — orphaned records are possible from typos or edge cases, though no active corruption has been observed.
- **Backup files are unencrypted**, and the PostgreSQL JSON-export fallback includes hashed (not plaintext, but still sensitive) password material alongside biometric metadata.

## 4. Camera & Real-World Operation

- **A camera that fails over to the built-in simulated/synthetic feed never automatically returns to the real hardware**, and only one offline alert is raised per failure — the system can run indefinitely on fabricated video with no further warning if that single alert is missed. This is the single most significant real-world operational gap found in this audit.
- **No multi-camera GPU memory budget exists.** Each camera loads an independent copy of the YOLO detection model and its own face-recognition sessions; on memory-constrained GPUs, enabling several cameras concurrently carries a real out-of-memory risk that is only handled reactively, per camera, after it occurs.
- **No real-world performance numbers exist for this system on any hardware.** The benchmarking scripts included in the repo are functional but have never been run and committed — do not assume any specific frame rate, latency, or resource ceiling without running them yourself on your target hardware.
- **The GPU-oriented Docker deployment does not require a GPU by default** — if the container's GPU access is misconfigured, the system silently runs full inference on CPU with only a log warning, which can look like a severe, unexplained performance regression rather than a configuration error.
- **On the cloud (Render) deployment path, employee face-photo uploads are written to the container's ephemeral filesystem with no persistent volume configured** — uploaded photos are lost on every redeploy or restart unless this is addressed before relying on cloud-hosted enrollment.

## 5. Security

- **One inference-triggering API route lacks role and rate-limit protection.** `/api/recognition/analyze-frame` runs the full detection/recognition pipeline synchronously for any logged-in user regardless of role, with no rate limit — a low-privilege account can degrade service for everyone by repeatedly calling it.
- **Client IP trust for rate limiting assumes a reverse proxy is always present.** In any deployment where the application is exposed directly (e.g., local/LAN mode), a client can manipulate request headers to acquire a fresh rate-limiting identity, weakening login-lockout and other per-IP protections.
- **No consent timestamp or data-retention policy field exists for biometric enrollment records.** Deletion is admin-triggered and reasonably thorough, but there is no automated mechanism to flag or purge long-inactive enrollments, and no recorded basis for demonstrating data-minimization compliance.
- **What was checked and found to be handled correctly:** SQL injection (fully parameterized queries throughout), path traversal on file uploads, CSRF coverage on both forms and JavaScript-driven requests, and the absence of any hardcoded default credentials.

## 6. User Interface

- **The Recognition console's "real-time" identity and confidence panel does not actually update live** — a user must manually refresh the page to see the result of a new detection; only aggregate KPI numbers refresh automatically.
- **Confidence scores are always displayed as a percentage regardless of which recognition backend produced them**, with no indication when the number came from the less-reliable LBPH fallback rather than the default SFace backend.
- **Multi-camera grid thumbnails do not appear to refresh**, while the FPS/latency text next to them continues to update — a frozen preview image can look live if a viewer isn't checking closely.
- **If the background live-status polling starts failing (e.g., the server becomes unreachable), the UI gives no visible indication** — dashboards and KPI tiles simply freeze at their last known values with no staleness warning.
- **One page (Attendance) has a page-specific accessibility gap** — no accessible labels were found anywhere on that template, unlike the rest of the application, which labels icon-only controls consistently.

## 7. Testing & Validation Gaps

- **Multi-face-per-frame behavior is undocumented and untested.** The recognizer only ever processes the single largest detected face in a crop by design — this is unverified by any automated test, so it is not protected against accidental regression.
- **No test simulates a database connection failure**, a missing/corrupted model file at startup, or a mid-stream camera disconnect, even though the underlying code appears to handle some of these cases gracefully by inspection.
- **The real CUDA/GPU code path is never exercised in continuous integration** (the CI runner has no GPU) — GPU correctness currently depends on manual verification only.
- What the test suite genuinely does well, for context: it loads real ONNX recognition models against real sample images and asserts on actual match/similarity output (not mocked), exercises concurrent database writes under synthetic load, and runs a real PostgreSQL contract test in CI rather than skipping it.

## 8. Explicit Unknowns

These are not bugs — they are questions this audit could not answer from source code alone and that require live testing, measurement, or external data to resolve:

- Actual false-accept/false-reject rates on your specific cameras, lighting, and enrolled population.
- Recognition accuracy variance across demographic groups.
- Real-world frame latency, throughput, and resource consumption under multi-camera load, on both CPU-only and GPU hardware.
- The practical success rate of a printed-photo or screen-replay presentation attack against the current anti-spoofing heuristic.
- Whether the anti-spoofing check is actually enforced end-to-end before any automated, consequential action.

---

For remediation priorities and effort estimates against every item above, see the roadmap in `AUDIT_REPORT.md` §J (Prioritized Improvement Roadmap).
