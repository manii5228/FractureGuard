# FractureGuard Milestone 7 verification

**Scope** · Local university research prototype for paired, de-identified pediatric wrist radiographs.

The project recording is available in local workspaces as `reports/FractureGuard_Milestone_7_Demo.mp4`. The recording covers patient upload and report download, reviewer annotation and release, case amendments, and administration. It uses a public wrist pair and a simulated processing failure for the recovery walkthrough.

## Run the local demo

Place the saved FP32 model at `reports/models/m6/yolo26n_fp32.onnx` and the frozen policy
at `reports/predictions/m4/m4_frozen_triage_policy.json`. Obtain those files from the project
team if your checkout does not have them. The worker checks both file hashes before inference.

Run these commands at the repository root with the project virtual environment active.

```powershell
python -m pip install -e ".[web,ml]"
python -m fractureguard.web migrate --noinput
python -m fractureguard.web bootstrap_admin operator
```

Choose the administrator password when prompted. In two terminal windows in the same environment, run:

```powershell
python -m fractureguard.web runworker
python -m fractureguard.web serve --port 8765
```

Open [FractureGuard on localhost](http://127.0.0.1:8765/). In **Operations**, issue two separate invites. Open each invite in a separate signed-out browser session using **Use an invitation or recovery code**. Activate both accounts and make one a Reviewer in Operations. Use the other as the Demo user. An administrator manages accounts and assignments. Review, signing, and release require an assigned Reviewer.

As the Demo user, create a case, choose the side, and add the two PNGs. As the Reviewer, claim the case once it enters the queue. Confirm the side and view labels, correct or approve boxes, enter your findings and impression, and save. Sign the previewed version with your password. Then confirm release as a separate action. Open the released report as the Demo user and download its PDF. Use separate browser profiles or private sessions for the three roles.

### Public demo pairs

Use a frontal and lateral PNG from the same de-identified GRAZPEDWRI-DX study.
Check the side and look for visible identifiers before uploading. The local test cohort
at `data/manifests/grazpedwri_m5_test_cohort.csv` indexes the original images under
`data/raw/grazpedwri-dx`. The browser check uses synthetic inputs by default.

## Acceptance evidence

| Requirement | Verification |
| --- | --- |
| Upload through PDF release | Submitted 12 public pairs through the web endpoint. The spawned CPU worker processed them, reviewer accounts edited and signed the findings, and the owner downloaded every released PDF. |
| Frozen inference | Four fixtures per preliminary outcome matched the saved M6 decisions. All maximum view scores were within 0.0005 of the saved FP32 scores. The app verified both model and policy SHA-256 before loading the worker. |
| Private release and role isolation | Direct report access before release returned 404, including after signing. A second owner and an unassigned reviewer were denied case access. Administrators could manage the queue. Reviewer role revocation invalidated the old session. |
| Invalid uploads and replacement | Missing, malformed, oversized and duplicate PNGs were rejected. A replacement changed one view and created a new revision. An expired job lease could not attach a result. Duplicate submission created one job. |
| Review and signed versions | A stale review or release was rejected. Review edits remained separate from the prediction. Two simultaneous claims and releases each produced one winner. Withdrawal revoked downloads and signing an amendment created a second immutable version. |
| Retention and recovery | Roles governed deletion. Encryption was checked on stored image and report content and backups. A restore of an older backup respected a later deletion and invalidated old sessions. |
| Desktop and mobile | Edge exercised keyboard focus, both upload previews, reviewer box editing and overlay alignment through zoom and resizing, the mobile view switch, signing, release, and PDF download at 390 px. The interface targets WCAG 2.2 AA. [W3C WCAG 2.2](https://www.w3.org/TR/WCAG22/) |

The final pass on 25 November 2026 passed five website tests, 44 existing research tests, and the Edge workflow. Contrast ratios of four primary color pairs were 14.04:1 for body text, 6.22:1 for muted text, 7.53:1 for the primary button label, and 4.91:1 for the focus ring against the page.

### Reproduce the checks

```powershell
python -m fractureguard.web check
python -m fractureguard.web test fractureguard.web --noinput
python -m pytest
python -m pip install playwright pip-audit
python scripts/verify_m7_browser.py
python -m pip_audit --progress-spinner off
```

The full Django suite needs the extracted public images. Use `--exclude-tag real_model` to run the workflow and security cases without the public image files. The browser test uses installed Microsoft Edge, an isolated temporary database, and a loopback server.

The default browser run uses synthetic inputs for UI testing. Run `python scripts/verify_m7_browser.py --screenshots work/m7-ui` to capture the reviewer and report screens using the real public pair `graz-0007-01` and the frozen CPU model. Both source views were checked for visible identifiers. The upload preserved their original 16-bit pixels exactly. The reviewer canvas displays a separate 8-bit contrast preview at the original image dimensions.

### Record the walkthrough

With Microsoft Edge, the model and policy, and the local public fixture images in place,
install the recording dependencies and run the recorder.

```powershell
python -m pip install playwright imageio-ffmpeg pypdfium2
python scripts/record_m7_demo.py work/m7-demo.mp4
```

## Performance

The benchmark used a warm CPU-only YOLO26n ONNX FP32 worker, four intra-op threads, batch size one, and an empty queue before each public pair. Upload validation measures server decoding and sanitization. Queue delay measures submission commit to job claim, with the test claiming each case immediately. Worker time includes image decryption and both predictions including postprocessing. PDF time measures rendering with reviewer-approved overlays.

| Stage | p95 in milliseconds |
| --- | ---: |
| Server upload validation | 229.9 |
| Queue delay | 9.9 |
| Worker processing | 182.3 |
| PDF generation | 533.7 |

The worker processing target was **5,000 ms**. This run measures the local workload of 12 pairs. It does not estimate performance under concurrent shared use.

## Security and operations

The security review used applicable ASVS 5.0 requirements as a baseline. It checked access rules, upload limits, session and token controls, report integrity, and deletion. After the Pillow 13.0.0 and cryptography 50.0.2 updates, `pip check` passed and `pip-audit` reported zero known vulnerabilities in the audited third-party dependencies. [OWASP ASVS](https://asvs.owasp.org/) · [OWASP File Upload Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html)

| Threat | Control and evidence |
| --- | --- |
| Cross-case access | Owner and assignment checks on every private route, transactional claims, separate administrator role, and private response caching directives. Role changes revoke existing sessions. |
| Malformed or excessive uploads | Waitress request cap, two-file limit, PNG signature and decode validation, small allowed set of grayscale modes, byte and pixel limits, metadata stripping, and decoded-content duplicate detection. Burned-in identifiers require manual checking. |
| Report tampering | AES-GCM authentication and stored digests protect snapshots and PDFs. Signing binds reviewer ID and timestamp to a specific version. Release separately checks the revision and version. |
| Accidental disclosure | In-app notices carry event and opaque case reference. Audit events carry actor, action, timestamp, case reference, result and version. Signed findings and uploaded file contents are excluded from routine logs. |
| Stolen staff credentials | Argon2id, rate limits, HTTPS-only shared cookies, idle and absolute expiry, one-use recovery codes, and staff TOTP with replay prevention. Shared-mode MFA logic was exercised in the test suite. |

Local test data and AES-GCM encrypted payloads are stored under `work/m7`. The account and case metadata live in SQLite. The local database file relies on host filesystem protection for that metadata. The development app keys and deletion receipts are in sibling directories and excluded from the database backup. The default 30-day retention rule follows case activity, with writes recorded immediately and page or file visits recorded at most every five minutes. Confirm a user’s requested deletion from Operations. The worker applies automatic retention and removes encrypted backups older than seven days.

### Shared-demo configuration

The service binds to loopback. A shared demo requires a local reverse proxy with HTTPS, ingress cap of 21,037,056 bytes, and restricted access to the demo audience. The proxy must set the trusted HTTPS header itself and remove any incoming value from external requests. Place the database and the deletion receipt store on encrypted storage with access restricted to the relevant service accounts. Supply the keys via the deployment environment and keep a protected copy separately from backups.

| Setting | Value |
| --- | --- |
| `FG_SHARED` | `1` |
| `FG_ALLOWED_HOSTS` | Comma-separated host names served by the TLS proxy |
| `FG_TRUST_TLS_PROXY` | `1` when the loopback proxy sets `X-Forwarded-Proto` |
| `FG_WEB_ROOT` | Private directory for the database and encrypted backups |
| `FG_DELETION_DIR` | Independent protected directory for encrypted deletion receipts |
| `FG_ENCRYPTED_VOLUME` | `1` after verifying host volume encryption |
| `FG_DJANGO_KEY` | Independently generated secret, at least 50 characters |
| `FG_DATA_KEY` | URL-safe Base64 encoding of 32 random bytes |

The shared configuration passed tests for HTTP-to-HTTPS redirection, HSTS, Secure SameSite cookies and staff MFA. The proxy and storage still require checks on the actual demo host. The application uses approved de-identified or synthetic cases for coursework.

Use `python -m fractureguard.web backup` to create an encrypted local database backup. To restore, stop the web service and worker, ensure the independent deletion receipt store is available, and run `python -m fractureguard.web restorebackup <path-to-backup.fgbackup> --offline`. Restoration stages the database, applies deletion receipts, clears sessions and invite and reset codes, then replaces the database. Review account roles and disablements after restoring an older snapshot.
