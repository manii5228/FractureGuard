# FractureGuard Website Requirements

**Milestone 7 · Local website implemented and verified · 25 November 2026**

FractureGuard lets a demo user submit two views of a de-identified pediatric wrist study, lets an authorized reviewer inspect and correct findings, and delivers the reviewer-approved report after release. See the [setup, test evidence and shared-demo checks](reports/M7_VERIFICATION.md).

## Scope and model

- The first release covers pediatric wrist and distal-forearm radiographs. A submission contains one frontal AP/PA view and one lateral view of the same study and side. Demo cases use approved public, de-identified images or synthetic fixtures.
- Use the frozen **YOLO26n ONNX FP32** artifact and the Milestone 4 policy. The pipeline uses percentile 1–99 normalization, aspect-preserving 640-pixel inference, maximum score across views, Platt calibration, and the existing three-way triage thresholds. Record the model hash and preprocessing and policy versions for each prediction.
- The reviewer sees **Suspected fracture**, **No fracture detected by model**, or **Uncertain** as a preliminary result. Every case requires review and explicit release. The demo user sees the released report and case status.
- Deferred scope includes fracture-subtype classification, other body parts and adult exams, single-view submissions, DICOM/PACS integrations, clinical deployment and real patient uploads. Any later clinical use requires institutional, privacy, security and clinical review. DICOM intake would also require a dedicated de-identification workflow. [DICOM confidentiality profiles](https://dicom.nema.org/medical/dicom/current/output/html/part15.html#chapter_E)

## Accounts and case access

| Role | Required capabilities | Case access |
| --- | --- | --- |
| Demo user | Sign in, create and submit a case, track status, replace images when requested, view and download the released report, request deletion. | Own cases and released reports. |
| Reviewer | View the team queue, claim or receive an assignment, review both views, edit findings, return cases, sign, and release reports. | Queue summaries and assigned case content. Claiming a case grants access after a server-side assignment check. |
| Administrator | Invite and disable accounts, assign roles, reassign cases, manage approved model versions, view security and audit records, enforce retention. | Operational metadata and audit events. Reviewing or signing requires separate reviewer authorization and assignment. |

Use invite-only accounts for the prototype and distinct demo accounts for each role. New accounts receive demo-user permissions by default. Privileged assignments and account disablement take effect server-side and are audited.

## Required screens and user actions

| Screen | Required behavior |
| --- | --- |
| Sign-in | Show the research-use notice and account recovery. After sign-in, open the workspace for the account's role. |
| My cases | List case reference, submission date, and status. Show the next action for drafts, returned cases, and released reports. |
| New case | Ask for side and show separate **AP/PA** and **Lateral** upload slots. Preview both views, let the user replace either one, and require confirmation that they belong to the same study and contain no identifiers. Avoid fields for patient name, birth date, or hospital number. |
| Case status | Show submission, processing, awaiting review, replacement requested, or report ready. Show actionable upload and processing errors in plain language. |
| Reviewer queue | Show case reference, age of request, assignment and readiness. Let reviewers filter by status and assignment. Flag uncertain or technically limited cases and keep all cases visible until resolved. Use oldest-first ordering within priority groups. |
| Review workspace | Show AP/PA and lateral side by side with stable view labels. Provide zoom, pan, reset, overlay toggle, and accept, reject, move, resize, or add a fracture box. Show the model result and warnings in a separate preliminary section. Provide a keyboard-operable way to select and edit boxes. |
| Report preview | Show the exact report version to be signed. Require reviewer findings and final impression, display the signing identity, then offer **Sign report** and **Release to case owner** as distinct actions. |
| Released report | Let the owner see and download the current released PDF after authentication. Show the amendment or withdrawal status if the report changes. |
| Administration | Provide account and role management, queue reassignment, model enable/disable controls, retention actions, and a filterable audit log. |

The reviewer receives an in-app notification when a case becomes ready or is assigned. The demo user receives one when replacement images are requested or a report is released. Email is optional and may contain only a generic event notice, an opaque case reference, and a link that requires sign-in. Create notifications after the corresponding state change commits and prevent duplicates on retry.

## Case processing and report release

1. **Draft → submitted.** Validate both upload slots server-side and freeze one revision of the input pair. Check for identical images across the slots and show a clear error if either image is missing or invalid. Identical submission retries return the same case revision.
2. **Submitted → processing → review required.** Run inference asynchronously in a bounded CPU worker. Retain original-coordinate boxes per view, scores, warnings, preliminary triage, processing timestamps, and run versions. Each job belongs to one case revision. Retries may never attach an old result to a newer revision.
3. **Review required → reviewed.** The assigned reviewer verifies the views and enters findings. Preserve the original model output separately from the reviewer's edits. Record who changed each marked region and when. If the study is technically unsuitable, return it with a short reason and accept a replacement revision owned by the same case.
4. **Reviewed → signed → released.** Re-authenticate the reviewer at signing. Bind reviewer's account ID, timestamp and report hash to the immutable signed version. Release is a separate authorized action. Serve the signed snapshot to the case owner only after release commits.

Reject invalid state transitions on the server. Keep a processing failure visible with retry or return options for authorized staff. A missing, invalid or failed model result cannot become a negative triage decision. For a corrected released report, withdraw the current release or create and sign a new version. Show only the active release to the owner and preserve the change history subject to retention rules.

### Report content

Use a fixed template containing the case reference, examination and view labels, side, technical limitations, reviewer findings, final impression, reviewer identity, signature time, and report version. The reviewer can write notes and choose structured fields. The released report renders only approved findings and approved annotations. The preliminary model results, scores, and unapproved overlays stay in the reviewer workspace. The research-use notice appears in the PDF and the report viewer.

Build PDF content from the signed snapshot. No automatic finding or subtype may be inserted from a model or generated from a note. If note editing assistance is considered later, the reviewer must explicitly approve every change before signing.

## Security and privacy requirements

Use applicable OWASP ASVS 5.0 controls as the verification baseline. Keep a short threat model covering cross-case access, malicious or oversized uploads, report tampering, disclosure through logs and notifications, and stolen staff accounts. Document what was checked and any open findings. [OWASP ASVS](https://asvs.owasp.org/)

| Area | Required controls |
| --- | --- |
| Authentication | Use a maintained authentication library or identity provider. If the app stores passwords, use Argon2id through a maintained library. Use random server-managed sessions with Secure, HttpOnly, SameSite cookies on HTTPS. Rotate sessions after sign-in and privilege changes, expire idle sessions, revoke on logout and role changes, protect reset tokens, and rate limit authentication. Require MFA for reviewer and administrator accounts on shared deployments. |
| Authorization | Deny access by default. Check the user's role, case ownership or assignment, and state for each read or write, including file access, progress endpoints, case claims, report downloads and release. Apply CSRF protection to state changes and make state transitions atomic. |
| Upload handling | Start with one PNG per view, up to 10 MiB per file, at most 4,096 pixels on either side and 8 megapixels decoded. Enforce caps at ingress and during decoding. Check file signature and decode with a maintained image library. Reject unsupported, malformed, mismatched and duplicate files. Generate private storage keys, strip ancillary metadata from the retained working image, and preserve its grayscale pixel depth for inference. Keep the preview separate. Burned-in text can remain after metadata removal, so require approved or manually checked de-identified inputs. [OWASP file upload guidance](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html) |
| Encryption and storage | Require HTTPS for shared access. Encrypt persisted private images, reports, database data and backups using supported storage encryption. Keep keys and service secrets outside code and data backups. Scope access to the app, worker, and administrative service accounts that need it. Serve case media through authorized application routes and use private, no-store caching for sensitive responses. |
| Browser and service controls | Use parameterized database queries, output escaping for notes and PDF fields, a restrictive Content Security Policy, anti-framing protection, and restricted cross-origin access. Bound uploads, per-account request rates, job retries and worker time. Logs and error messages omit tokens, images, report text and raw file paths. |
| Audit and versioning | Record sign-in and permission changes, case access, upload, assignment, inference, corrections, sign, release, report access, withdrawal and deletion. Keep actor, action, timestamp, case reference, result and version. Protect audit records from ordinary editing and avoid writing clinical free text to them. |
| Retention and recovery | Define and test who can delete a case and when. Proposed demo default is 30 days after last activity, configurable by an administrator. Deletion revokes downloads and purges active copies and generated previews and reports. Encrypted backups expire on a bounded schedule. Restore tests must account for deletions so old releases cannot become visible again. |
| Deployment checks | Use separate test accounts and de-identified fixtures, check dependencies and stored secrets, exercise access and release tests, and review logs and backup restoration. Fix release-blocking security findings before a shared demo. |

## Visual design and accessibility

- Use a restrained application layout with a light neutral shell, one muted teal accent for primary actions, high-contrast text, and a dark canvas for radiographs. Use a single legible sans-serif family, consistent spacing and predictable buttons. Reserve warning colors for warnings and include a text label with each status.
- Start signed-in users on their actual work screen. Use a plain case table with useful dates, statuses, and filters. Give the reviewer workspace the most room. The two image panels carry fixed view labels, and an adjacent findings panel holds the notes and review actions. Use real demo radiographs and content that reflects the current case.
- On narrow screens, keep upload, status and the released report usable. Let reviewers switch between full-width views on smaller screens while retaining side and view labels. Make release and withdrawal actions explicit, with a clear confirmation and keyboard focus return.
- Cover empty, loading, failed, returned, signed and released states with brief text and a next action. Keep labels visible, show inline errors beside their inputs, announce async status updates to assistive technology, and provide usable focus indicators. Target WCAG 2.2 AA. [WCAG 2.2](https://www.w3.org/TR/WCAG22/)

## Performance and operations

- Keep inference off the web request thread. Test on the development CPU with batch size one and record upload/validation time, queue delay, worker processing time, and PDF creation separately. The proposed demo target is worker processing p95 within five seconds for a valid pair using a warm worker and an empty queue. The earlier model benchmark is a reference measurement, and M7 must measure the actual web workflow.
- Provide a repeatable local setup, a small approved demo case set, and separate development and shared-demo configuration. Track queue health, job failures, storage usage, and model availability without patient-level telemetry. Make it possible to pause inference on a model version while completing reviews already in progress.

## Milestone 7 acceptance checks

| Check | Required evidence |
| --- | --- |
| Complete case | A demo user submits two approved views, the CPU worker runs the frozen pipeline, a reviewer corrects a box and signs, and the case owner receives the released PDF. The audit log covers the entire path. |
| Reviewer-only release | All three model outcomes reach the review queue. Direct viewing or downloading before release is refused. Signing alone leaves the report private. |
| Isolation | A second demo user cannot read the case, status, preview or PDF. An unassigned reviewer cannot read private case content. Role changes revoke the old access. |
| Upload and recovery | Missing, malformed, oversized and duplicate inputs produce actionable errors. A returned upload creates a new revision. Duplicate submissions, retries and late job completions cannot overwrite current results. |
| Version integrity | Model and policy identifiers stay attached to the case. Editing a signed report requires a new version. A withdrawn report stops being served. Concurrent claim or release attempts produce one committed outcome. |
| Privacy and deletion | Demo files stay private and the encryption configuration is documented. Notifications contain no scores, findings or images. Deleting or expiring a case revokes file access and creates an audit event. |
| Interface | Verify keyboard-only upload, review and report access, visible focus, contrast, readable status messages, and narrow-width layouts. Check the radiograph overlays stay aligned when zooming and resizing. |
| Reproducibility | Match frozen-pipeline scores and triage within established tolerances on approved fixtures. Record web timings and retain the model/version and security test evidence in the project. |

The local implementation follows the approved paired-PNG scope, three account roles, and a 30-day default retention period. Shared HTTPS and encrypted host storage must be verified on the actual deployment host before sharing the demo.
