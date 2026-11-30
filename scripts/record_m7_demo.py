"""Record a captioned Milestone 7 demo in an isolated local workspace."""

import argparse
import base64
import multiprocessing
import os
import secrets
import socket
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from html import escape
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

import imageio_ffmpeg
import numpy as np
import pyotp
import pypdfium2
from PIL import Image
from playwright.sync_api import expect, sync_playwright
from verify_m7_browser import PUBLIC_PAIR, serve_preview

from fractureguard.paths import PROJECT_ROOT

VIEWPORT = {"width": 1600, "height": 900}
PASSWORD = secrets.token_urlsafe(23)
SECOND_PASSWORD = secrets.token_urlsafe(23)
PUBLIC_IMAGES = PROJECT_ROOT / "data/raw/grazpedwri-dx/images"
ROLES = {"admin": "demo-admin", "patient": "demo-patient", "reviewer": "demo-doctor"}

# This script runs in the recording browser only. Invite values never reach a video frame.
RECORDING_MASK = """
(() => {
  const protect = () => {
    for (const element of document.querySelectorAll('.callout code')) {
      if (!element.closest('section[role="status"]') || element.dataset.recordingCode) continue;
      element.dataset.recordingCode = element.textContent.trim();
      element.textContent = '•••••••••••• (masked for recording)';
    }
    for (const input of document.querySelectorAll('input[name="token"], input[name="code"]')) {
      if (input.type !== 'password') input.type = 'password';
    }
  };
  new MutationObserver(protect).observe(document, {childList: true, subtree: true});
  document.addEventListener('mousemove', (event) => {
    let cursor = document.getElementById('demo-cursor');
    if (!cursor && document.body) {
      cursor = document.createElement('div');
      cursor.id = 'demo-cursor';
      Object.assign(cursor.style, {
        position: 'fixed', width: '18px', height: '18px', border: '2px solid white',
        borderRadius: '50%', background: '#0a5f57', zIndex: '2147483647',
        pointerEvents: 'none', boxShadow: '0 1px 4px #182732',
        transform: 'translate(-50%, -50%)'
      });
      document.body.append(cursor);
    }
    if (cursor) {
      cursor.style.left = event.clientX + 'px';
      cursor.style.top = event.clientY + 'px';
    }
  });
})();
"""


def png_buffer(data):
    return {"name": "demo-view.png", "mimeType": "image/png", "buffer": data}


def public_views():
    return {label: (PUBLIC_IMAGES / name).read_bytes() for label, name in PUBLIC_PAIR.items()}


def dim_view(data):
    with Image.open(BytesIO(data)) as original:
        pixels = (np.asarray(original).astype(np.uint32) // 3).astype(np.uint16)
    png = BytesIO()
    Image.fromarray(pixels).save(png, format="PNG")
    return png.getvalue()


def run_database(action):
    from django.db import connections

    try:
        return action()
    finally:
        connections.close_all()


class Demo:
    def __init__(self, page, url, engine, executor, pace, otp):
        self.page = page
        self.url = url
        self.engine = engine
        self.executor = executor
        self.pace = pace
        self.otp = otp
        self.started = monotonic()
        self.cues = []
        self.sessions = {}
        self.role = None

    def cue(self, chapter, text):
        print(f"{chapter} | {text}", flush=True)
        self.cues.append((monotonic() - self.started, chapter, text))

    def hold(self, seconds=3):
        self.page.wait_for_timeout(seconds * self.pace * 1000)

    def go(self, path):
        response = self.page.goto(self.url + path, wait_until="load")
        assert response and response.ok, path

    def role_page(self, role, path=None):
        if self.role:
            self.sessions[self.role] = self.page.context.cookies()
        self.role = role
        self.page.context.clear_cookies()
        if role in self.sessions:
            self.page.context.add_cookies(self.sessions[role])
        self.go(path or "/")

    def button(self, name):
        return self.page.get_by_role("button", name=name, exact=True)

    def field(self, name):
        return self.page.get_by_label(name, exact=True)

    def login(self, role, password=PASSWORD):
        self.field("Account name").fill(ROLES[role])
        self.field("Password").fill(password)
        self.button("Sign in").click()

    def activate(self, token, password):
        self.field("Access code").fill(token)
        self.field("New password").fill(password)
        self.field("Confirm password").fill(password)
        self.button("Save password").click()

    def token(self):
        return self.page.locator("code[data-recording-code]").get_attribute("data-recording-code")

    def work(self, *, fail=False):
        from fractureguard.web.worker import process_one

        predict = (lambda _images: None) if fail else self.engine.predict
        assert self.executor.submit(run_database, lambda: process_one(predict)).result(timeout=40)

    def add_files(self, views):
        for field_name, contents in views.items():
            self.field(field_name).set_input_files(png_buffer(contents))

    def new_case(self):
        self.button("New case").click()
        self.page.get_by_role("combobox", name="Side", exact=True).select_option("R")
        path = self.page.url.removeprefix(self.url)
        reference = self.page.get_by_role("heading", level=1).inner_text()
        return path, reference

    def submit(self):
        self.page.locator("[name=attest]").check()
        self.button("Submit for review").click()

    def reader_path(self, patient_path):
        return patient_path.replace("/cases/", "/review/")

    def confirm(self, button):
        self.page.locator('input[name="confirm"]').check()
        self.button(button).click()

    def sign(self):
        self.field("Your current password").fill(PASSWORD)
        self.button("Sign report").click()
        expect(self.page.get_by_role("heading", name="Release to case owner")).to_be_visible()

    def report_fields(self, *, amended=False):
        self.page.locator("textarea[name=findings]").fill(
            "Both public wrist views reviewed. Coursework example."
        )
        self.page.locator("textarea[name=limitations]").fill(
            "De-identified public demonstration study."
        )
        self.page.locator("textarea[name=notes]").fill(
            "Amendment records the technical review." if amended else "Reviewed both image views."
        )
        self.page.locator("textarea[name=impression]").fill("FractureGuard research demonstration.")
        self.page.locator("[name=verify_views]").check()
        self.hold(2.2)
        self.button("Save and preview report").click()

    def card(self, title, eyebrow, content):
        self.page.goto("about:blank")
        self.page.set_content(
            """<!doctype html><meta charset="utf-8"><style>
            * {box-sizing:border-box} body {margin:0;height:100vh;display:grid;place-items:center;
            background:#eff4f2;color:#15272e;font:25px/1.45 Segoe UI,sans-serif}
            main {width:1060px;padding:58px 68px;border-left:6px solid #0a5f57}
            h1 {font-size:84px;letter-spacing:-.055em;line-height:1.04;margin:24px 0 30px}
            h2 {font-size:27px;color:#0a5f57;letter-spacing:.055em;margin:0}
            p {max-width:940px;margin:.65em 0;color:#405660}
            .pages {display:flex;gap:18px;justify-content:center}
            img {height:660px;max-width:54vw;object-fit:contain;box-shadow:0 4px 25px #c3d3d0}
            main.pdf {width:1400px;padding:10px;border:0}
            .pdf h2 {margin:0 0 18px;text-align:center}
            </style>"""
            + (
                f'<main class="pdf"><h2>{escape(title)}</h2>{content}</main>'
                if not eyebrow
                else f"<main><h2>{escape(eyebrow)}</h2><h1>{escape(title)}</h1>{content}</main>"
            )
        )

    def enrollment(self):
        page = self.page
        self.cue(
            "01  /  Access", "The administrator signs in and verifies a staff authenticator code."
        )
        self.role_page("admin", "/login/")
        self.hold(1.7)
        self.login("admin")
        self.hold(2.5)
        self.field("Authenticator code").fill(self.otp.now())
        self.button("Verify").click()
        self.cue(
            "01  /  Access", "The administrator creates an invite for a new patient demo account."
        )
        self.field("New account name").fill(ROLES["patient"])
        self.hold(1.3)
        self.button("Issue invite").click()
        invite = self.token()
        self.hold(3.6)
        self.cue(
            "01  /  Access", "The patient uses the private one-time invite and sets a password."
        )
        self.role_page("patient", "/account/access/")
        self.hold(2.7)
        self.activate(invite, PASSWORD)
        self.login("patient")
        expect(page.get_by_role("heading", name="My cases")).to_be_visible()
        self.hold(2.6)

    def upload_case(self, views):
        self.cue(
            "02  /  Patient",
            "A new case asks for the wrist side and separate AP/PA and lateral views.",
        )
        path, reference = self.new_case()
        self.hold(2.2)
        self.cue("02  /  Patient", "The upload checks reject using the same image in both slots.")
        duplicate = {key: views["Frontal PNG"] for key in views}
        self.add_files(duplicate)
        self.submit()
        expect(self.page.get_by_text("Use a different image for the lateral view.")).to_be_visible()
        self.hold(3.9)
        self.cue(
            "02  /  Patient",
            "The patient previews both de-identified views and confirms they match.",
        )
        self.page.get_by_role("combobox", name="Side", exact=True).select_option("R")
        self.add_files(views)
        self.page.locator("#frontal-preview").scroll_into_view_if_needed()
        self.hold(5)
        self.submit()
        self.cue("02  /  Patient", "The patient can follow the status while the CPU worker runs.")
        expect(self.page.get_by_text("Preparing your study")).to_be_visible()
        self.hold(3)
        self.work()
        self.go(path)
        expect(self.page.get_by_role("heading", name="In review", exact=True)).to_be_visible()
        self.hold(4.4)
        return path, reference

    def review_and_release(self, path, reference):
        page = self.page
        reviewer_path = self.reader_path(path)
        self.cue(
            "03  /  Reviewer",
            "The doctor sees the ready notification, filters the queue, and claims the case.",
        )
        self.role_page("reviewer", "/login/")
        self.login("reviewer")
        page.locator("select[name=status]").select_option("review_required")
        page.locator("select[name=assignment]").select_option("unassigned")
        self.button("Apply filters").click()
        self.hold(4.5)
        row = page.get_by_role("row").filter(has_text=reference)
        row.get_by_role("button", name="Claim case").click()
        self.cue(
            "03  /  Reviewer",
            "Both views and the preliminary model score are visible only inside review.",
        )
        expect(page.get_by_text("No fracture detected by model")).to_be_visible()
        self.hold(4.2)
        frontal = page.locator('[data-view="frontal"]')
        self.cue("03  /  Reviewer", "Zoom, pan, hide the overlay, then reset to the original view.")
        for control in ["Zoom in", "Pan left", "Boxes", "Boxes", "Reset"]:
            frontal.get_by_role("button", name=control, exact=True).click()
            self.hold(1.25)
        self.cue(
            "03  /  Reviewer",
            "The reviewer selects a model box, adjusts its bounds, and rejects it.",
        )
        chooser = page.get_by_role("combobox", name="Box", exact=True)
        chooser.select_option("model-frontal-0")
        original = {
            field: float(self.field(field).input_value())
            for field in ("Left", "Top", "Right", "Bottom")
        }
        self.field("Left").fill(str(int(original["Left"]) + 3))
        self.field("Bottom").fill(str(int(original["Bottom"]) + 4))
        self.button("Update").click()
        self.hold(2.5)
        self.button("Reject").click()
        self.hold(2.4)
        self.cue(
            "03  /  Reviewer",
            "The doctor can add and approve a separate annotation for the report.",
        )
        chooser.select_option("")
        for field, value in original.items():
            self.field(field).fill(str(round(value, 2)))
        self.button("Approve / add").click()
        expect(frontal.locator("rect.approved")).to_have_count(1)
        self.hold(3.5)
        self.cue(
            "04  /  Report", "The reviewer adds findings, limitations, notes, and an impression."
        )
        self.report_fields()
        page.get_by_role("heading", name="Wrist study report").scroll_into_view_if_needed()
        self.hold(4.5)
        self.cue(
            "04  /  Report", "The doctor reviews the draft and re-enters a password to sign it."
        )
        self.field("Your current password").scroll_into_view_if_needed()
        self.hold(2.8)
        self.sign()
        self.cue(
            "04  /  Report", "Signing locks this version. The patient still sees Awaiting release."
        )
        self.role_page("patient", path)
        expect(page.get_by_text("Awaiting release")).to_be_visible()
        assert page.request.get(self.url + path + "report.pdf").status == 404
        self.hold(4.4)
        self.cue("04  /  Report", "The doctor separately confirms release to the case owner.")
        self.role_page("reviewer", reviewer_path + "report/")
        self.button("Release report").scroll_into_view_if_needed()
        self.hold(3.2)
        self.confirm("Release report")
        self.cue(
            "05  /  Patient", "A report-ready notification leads the patient to the signed report."
        )
        self.role_page("patient", "/")
        expect(page.get_by_text("Report released")).to_be_visible()
        self.hold(3.3)
        page.get_by_role("link", name="Open report", exact=True).click()
        page.get_by_role("link", name="Read report", exact=True).click()
        self.hold(4.2)
        self.cue(
            "05  /  Patient",
            "The downloaded PDF contains the signed findings and approved overlay.",
        )
        with page.expect_download() as download:
            page.get_by_role("link", name="Download PDF").click()
        pdf = download.value.path().read_bytes()
        assert pdf.startswith(b"%PDF")
        self.show_pdf(pdf)
        self.hold(5.1)

    def show_pdf(self, pdf):
        pages = pypdfium2.PdfDocument(pdf)
        images = []
        try:
            for sheet in pages:
                bitmap = sheet.render(scale=1.35)
                output = BytesIO()
                bitmap.to_pil().save(output, format="PNG")
                images.append(base64.b64encode(output.getvalue()).decode())
                bitmap.close()
                sheet.close()
        finally:
            pages.close()
        content = "".join(f'<img src="data:image/png;base64,{image}">' for image in images)
        self.card("Downloaded signed PDF", "", f'<div class="pages">{content}</div>')

    def amend(self, path):
        page = self.page
        reviewer_path = self.reader_path(path)
        self.cue(
            "06  /  Amendment",
            "A reviewer can withdraw a released report before issuing a correction.",
        )
        self.role_page("reviewer", reviewer_path + "report/")
        self.button("Withdraw release").scroll_into_view_if_needed()
        self.hold(2.8)
        self.confirm("Withdraw release")
        self.role_page("patient", path)
        expect(page.get_by_role("heading", name="Report withdrawn")).to_be_visible()
        assert page.request.get(self.url + path + "report.pdf").status == 404
        self.hold(3.6)
        self.cue(
            "06  /  Amendment",
            "The corrected report is saved as a new version, signed, and released.",
        )
        self.role_page("reviewer", reviewer_path)
        self.report_fields(amended=True)
        self.sign()
        self.confirm("Release report")
        self.role_page("patient", path + "report/")
        expect(page.get_by_text("Report version 2", exact=False)).to_be_visible()
        self.hold(5.2)

    def recover_case(self, views):
        page = self.page
        self.cue(
            "07  /  Recovery",
            "A second case demonstrates a simulated processing failure and recovery.",
        )
        self.role_page("patient", "/")
        path, reference = self.new_case()
        self.add_files({**views, "Lateral PNG": dim_view(views["Lateral PNG"])})
        self.submit()
        self.work(fail=True)
        self.go(path)
        expect(page.get_by_role("heading", name="Processing failed")).to_be_visible()
        self.hold(4.1)
        self.cue(
            "07  /  Recovery", "Operations assigns the failed case to the doctor for follow-up."
        )
        self.role_page("admin", "/operations/")
        assignment = page.locator("form").filter(has_text=reference)
        reviewer_id = (
            assignment.locator("option").filter(has_text=ROLES["reviewer"]).get_attribute("value")
        )
        assignment.locator('select[name="reviewer_id"]').select_option(reviewer_id)
        self.hold(2.8)
        assignment.get_by_role("button", name="Assign", exact=True).click()
        self.cue(
            "07  /  Recovery", "The doctor receives the assignment and retries the failed CPU job."
        )
        self.role_page("reviewer", "/review/")
        row = page.get_by_role("row").filter(has_text=reference)
        row.get_by_role("link", name="Open review").click()
        self.hold(3.3)
        self.button("Retry processing").click()
        self.work()
        self.go(self.reader_path(path))
        self.cue(
            "07  /  Recovery",
            "The doctor can return the case with a reason and request a replacement view.",
        )
        page.get_by_text("Request replacement images", exact=True).click()
        self.field("Reason visible to the case owner").fill(
            "Please replace the dimmed lateral view with the original export."
        )
        self.hold(3.9)
        self.button("Return to case owner").click()
        self.cue(
            "07  /  Recovery",
            "The patient replaces only the lateral view. The new submission is revision 2.",
        )
        self.role_page("patient", path)
        expect(
            page.get_by_text("Please replace the dimmed lateral view", exact=False)
        ).to_be_visible()
        self.hold(2.6)
        self.add_files({"Lateral PNG": views["Lateral PNG"]})
        self.submit()
        self.work()
        self.go(path)
        expect(page.get_by_text("Right wrist · Revision 2")).to_be_visible()
        self.hold(4.2)
        return path, reference

    def operations(self, path, reference):
        from django.core.management import call_command

        page = self.page
        self.cue(
            "08  /  Operations",
            "The patient requests deletion. The administrator confirms it in Operations.",
        )
        self.button("Request case deletion").click()
        expect(page.get_by_text("Deletion requested.", exact=False)).to_be_visible()
        self.hold(2.6)
        self.executor.submit(run_database, lambda: call_command("backup")).result(timeout=15)
        self.role_page("admin", "/operations/")
        deletion = page.get_by_role("checkbox", name=f"Confirm permanent deletion of {reference}")
        deletion.check()
        self.hold(2.7)
        self.button("Delete case data").click()
        assert len(page.get_by_text("No pending requests.").all()) == 1
        self.cue(
            "08  /  Operations",
            "The audit log records the deletion without showing private images or notes.",
        )
        self.field("Event").fill("case_deleted")
        self.field("Case reference").fill(reference)
        self.button("Filter").click()
        expect(page.get_by_role("cell", name="case_deleted")).to_be_visible()
        page.get_by_role("cell", name=reference).scroll_into_view_if_needed()
        self.hold(4.4)
        self.cue(
            "08  /  Operations",
            "Operations can pause inference, change retention, and resume processing.",
        )
        self.go("/operations/")
        self.field("Enable the approved model").uncheck()
        self.field("Retention in days").fill("14")
        self.button("Save settings").click()
        expect(page.get_by_text("YOLO26n FP32 · Paused", exact=False)).to_be_visible()
        self.hold(3.5)
        self.field("Enable the approved model").check()
        self.field("Retention in days").fill("30")
        self.button("Save settings").click()
        self.hold(2)
        self.cue(
            "08  /  Operations",
            "Account roles and enabled status are managed separately from case review.",
        )
        account = page.locator("details").filter(has_text="demo-cover")
        account.locator("summary").click()
        account.locator('select[name="role"]').select_option("reviewer")
        self.hold(2.3)
        account.get_by_role("button", name="Save account").click()
        account.locator("summary").click()
        account.get_by_role("checkbox", name="Enabled").uncheck()
        account.get_by_role("button", name="Save account").click()
        expect(account.locator("summary")).to_contain_text("Inactive")
        self.hold(2.5)
        self.cue(
            "08  /  Operations",
            "Recovery codes are one-use. The patient can reset the password and sign out.",
        )
        patient = page.locator("details").filter(has_text=ROLES["patient"])
        patient.locator("summary").click()
        patient.get_by_role("button", name="Issue recovery code").click()
        reset = self.token()
        self.hold(2.3)
        self.role_page("patient", "/")
        self.button("Sign out").click()
        page.get_by_role("link", name="Use an invitation or recovery code").click()
        self.activate(reset, SECOND_PASSWORD)
        self.login("patient", SECOND_PASSWORD)
        assert page.request.get(self.url + path).status == 404
        self.button("Sign out").click()
        self.hold(2.6)

    def record(self):
        self.cue("FractureGuard", "Milestone 7 website demonstration")
        self.card(
            "FractureGuard",
            "MILESTONE 7  /  WEB WORKFLOW",
            "<p>From two wrist X-rays to a reviewer-approved report.</p>"
            "<p>Patient demo · Doctor review · Administration</p>"
            "<p>University research prototype using a de-identified public study.</p>",
        )
        self.hold(4.7)
        self.enrollment()
        views = public_views()
        path, reference = self.upload_case(views)
        self.review_and_release(path, reference)
        self.amend(path)
        recovery_path, recovery_reference = self.recover_case(views)
        self.operations(recovery_path, recovery_reference)
        self.cue(
            "08  /  Operations",
            "An encrypted backup was restored offline. The deleted case stayed deleted.",
        )
        self.card(
            "Encrypted backup and restore",
            "OPERATIONS  /  RECOVERY CHECK",
            "<p>The backup was captured before deletion.</p>"
            "<p>Offline restoration applied the deletion receipt and invalidated old sessions.</p>",
        )
        self.hold(4.5)
        self.cue("FractureGuard", "Milestone 7 local prototype")
        self.card(
            "Reviewer-controlled release",
            "MILESTONE 7  /  COMPLETE LOCAL WORKFLOW",
            "<p>Paired radiographs · Local CPU inference · Versioned report</p>"
            "<p>Role-scoped access · Encrypted storage and backups · Audit and retention</p>"
            "<p>For university research and demonstration.</p>",
        )
        self.hold(5)
        return monotonic() - self.started, recovery_reference


def ass_timestamp(seconds):
    centiseconds = round(seconds * 100)
    minutes, remaining = divmod(centiseconds, 6000)
    seconds, hundredths = divmod(remaining, 100)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{hundredths:02d}"


def encode(video, directory, output, cues, end):
    header = (
        """[Script Info]
ScriptType: v4.00+
PlayResX: 1600
PlayResY: 1000
WrapStyle: 0
[V4+ Styles]
"""
        + (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Caption,Segoe UI,27,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,"
            "0,0,0,0,100,100,0,0,1,0,0,1,38,38,17,1\n"
        )
        + """\
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    )
    events = []
    for index, (start, label, caption) in enumerate(cues):
        finish = cues[index + 1][0] if index + 1 < len(cues) else end
        line = rf"{{\fs19\b1\c&HCFEEAE&}}{label}\N{{\fs27\b0\c&HFFFFFF&}}{caption}"
        events.append(
            f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(finish)},Caption,,0,0,0,,{line}"
        )
    (directory / "captions.ass").write_text(header + "\n".join(events), encoding="utf-8")
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            encoder,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-vf",
            "pad=1600:1000:0:0:0x142b30,ass=captions.ass",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=FractureGuard — Milestone 7 Demo",
            str(output),
        ],
        cwd=directory,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pace", type=float, default=1.0)
    options = parser.parse_args()
    output = options.output.resolve()
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        os.environ.update(
            DJANGO_SETTINGS_MODULE="fractureguard.web.settings",
            FG_SHARED="0",
            FG_WEB_ROOT=folder,
            FG_WEB_KEYS=str(directory / "keys"),
            FG_DELETION_DIR=str(directory / "deletions"),
            FG_ALLOWED_HOSTS="127.0.0.1",
            FG_DJANGO_KEY=secrets.token_urlsafe(48),
            FG_DATA_KEY=base64.urlsafe_b64encode(secrets.token_bytes(32)).decode(),
        )
        import django

        django.setup()
        from django.core.management import call_command
        from django.db import connections

        from fractureguard.web.models import Case, User
        from fractureguard.web.security import seal
        from fractureguard.web.worker import SupervisedInference

        call_command("migrate", interactive=False, verbosity=0)
        admin = User.objects.create_user(username=ROLES["admin"], role="admin", password=PASSWORD)
        otp = pyotp.TOTP(pyotp.random_base32())
        admin.otp_secret = seal(otp.secret.encode(), f"otp:{admin.pk}")
        admin.save(update_fields=["otp_secret"])
        User.objects.create_user(username=ROLES["reviewer"], role="reviewer", password=PASSWORD)
        User.objects.create_user(username="demo-cover", role="demo", password=PASSWORD)
        connections.close_all()
        with socket.socket() as port_reservation:
            port_reservation.bind(("127.0.0.1", 0))
            port = port_reservation.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        service = multiprocessing.get_context("spawn").Process(target=serve_preview, args=(port,))
        engine = SupervisedInference()
        try:
            engine.start()
            service.start()
            for _ in range(40):
                try:
                    with urlopen(url, timeout=1) as response:
                        assert response.status == 200
                    break
                except URLError:
                    if not service.is_alive():
                        raise
                    sleep(0.25)
            else:
                raise RuntimeError("Demo web server did not start")
            with sync_playwright() as playwright, ThreadPoolExecutor(max_workers=1) as executor:
                browser = playwright.chromium.launch(channel="msedge")
                context = browser.new_context(
                    viewport=VIEWPORT,
                    accept_downloads=True,
                    record_video_dir=directory,
                    record_video_size=VIEWPORT,
                )
                context.add_init_script(RECORDING_MASK)
                page = context.new_page()
                page.set_default_timeout(8000)
                video = page.video
                demo = Demo(page, url, engine, executor, options.pace, otp)
                end, removed_reference = demo.record()
                context.close()
                browser.close()
                assert video
                video_path = video.path()
        finally:
            if service.pid is not None:
                service.terminate()
                service.join(timeout=10)
            service.close()
            engine.close()
            connections.close_all()
        backup = next((directory / "backups").glob("*.fgbackup"))
        assert not backup.read_bytes().startswith(b"SQLite format 3")
        call_command("restorebackup", backup, offline=True)
        assert any(
            case.reference == removed_reference for case in Case.objects.filter(status="deleted")
        )
        connections.close_all()
        encode(video_path, directory, output, demo.cues, end)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
