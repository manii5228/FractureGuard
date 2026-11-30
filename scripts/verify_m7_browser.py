"""Verify the local M7 interface in Edge. Screenshot runs use a public wrist pair."""

import argparse
import base64
import multiprocessing
import os
import re
import secrets
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

from fractureguard.paths import PROJECT_ROOT

PUBLIC_PAIR = {
    "Frontal PNG": "0007_0812696320_01_WRI-R1_M015.png",
    "Lateral PNG": "0007_0812696396_01_WRI-R2_M015.png",
}


def serve_preview(port):
    import django
    from django.core.management import call_command

    django.setup()
    call_command("serve", port=port)


def keyboard_submit(control):
    control.focus()
    control.press("Enter")


def login(page, url, name, password):
    page.goto(url)
    page.keyboard.press("Tab")
    expect(page.get_by_text("Skip to content")).to_be_focused()
    assert page.get_by_text("Skip to content").evaluate(
        "(element) => getComputedStyle(element).outlineStyle === 'solid'"
    )
    field = page.get_by_label("Account name")
    field.focus()
    field.fill(name)
    page.keyboard.press("Tab")
    expect(page.get_by_label("Password")).to_be_focused()
    page.keyboard.type(password)
    keyboard_submit(page.get_by_role("button", name="Sign in"))


def verify(browser, url, password, screenshots):
    from django.db import connections

    from fractureguard.web.cases import review_data
    from fractureguard.web.models import Case
    from fractureguard.web.tests import image, synthetic_prediction
    from fractureguard.web.worker import SupervisedInference, process_one

    owner = browser.new_page(viewport={"width": 390, "height": 844}, accept_downloads=True)
    login(owner, url, "demo-user", password)
    keyboard_submit(owner.get_by_role("button", name="New case"))
    owner.get_by_role("combobox", name="Side", exact=True).select_option(
        "R" if screenshots else "L"
    )
    source = PROJECT_ROOT / "data/raw/grazpedwri-dx/images"
    for label, seed in (("Frontal PNG", 1), ("Lateral PNG", 2)):
        field = owner.get_by_label(label)
        field.focus()
        expect(field).to_be_focused()
        content = (source / PUBLIC_PAIR[label]).read_bytes() if screenshots else image(seed).read()
        field.set_input_files({"name": "fixture.png", "mimeType": "image/png", "buffer": content})
        description = f"Selected {label.split()[0].lower()} radiograph"
        expect(owner.get_by_alt_text(description)).to_be_visible()
    attestation = owner.get_by_role("checkbox")
    attestation.focus()
    attestation.press("Space")
    keyboard_submit(owner.get_by_role("button", name="Submit for review"))
    expect(owner.get_by_text("Preparing your study")).to_be_visible()

    def prepare_review():
        engine = SupervisedInference()
        try:
            if screenshots:
                assert process_one(engine.predict)
                case = Case.objects.get()
                prediction, _ = review_data(case.revisions.get())
                assert prediction["outcome"] == "no_fracture_detected"
                assert abs(prediction["fused_max_score"] - 0.08018413186073303) <= 0.0005
                return case
            assert process_one(lambda views: synthetic_prediction())
            return Case.objects.get()
        finally:
            engine.close()
            connections.close_all()

    with ThreadPoolExecutor(max_workers=1) as executor:
        case = executor.submit(prepare_review).result(timeout=90)

    reader = browser.new_page(viewport={"width": 1440, "height": 900})
    login(reader, url, "demo-reviewer", password)
    keyboard_submit(reader.get_by_role("button", name="Claim case"))
    expect(reader.get_by_role("heading", name=case.reference)).to_be_visible()
    frontal = reader.locator('[data-view="frontal"]')
    overlay = frontal.locator("rect")
    expect(overlay).to_have_count(1)
    expect(frontal.locator("image")).to_be_visible()
    if screenshots:
        expect(reader.get_by_text("No fracture detected by model")).to_be_visible()
        reader.wait_for_load_state()
        reader.screenshot(path=screenshots / "review-desktop.png")
    keyboard_submit(frontal.get_by_role("button", name="Zoom in"))
    transform = frontal.locator("[data-image]")
    expect(transform).to_have_attribute("transform", re.compile(r"translate.*"))
    overlay_alignment = """(rect) => {
        const group = rect.closest('[data-image]');
        const matrix = group.querySelector('image').getScreenCTM();
        const point = new DOMPoint(+rect.getAttribute('x'), +rect.getAttribute('y'));
        const mapped = point.matrixTransform(matrix);
        const bounds = rect.getBoundingClientRect();
        return Math.abs(mapped.x - bounds.left) <= 1 && Math.abs(mapped.y - bounds.top) <= 1;
    }"""
    assert overlay.evaluate(overlay_alignment)
    keyboard_submit(frontal.get_by_role("button", name="Boxes"))
    expect(frontal.locator("[data-overlays]")).to_have_attribute("visibility", "hidden")
    keyboard_submit(frontal.get_by_role("button", name="Boxes"))
    reader.set_viewport_size({"width": 390, "height": 844})
    assert overlay.evaluate(overlay_alignment)
    keyboard_submit(reader.get_by_role("button", name="Lateral", exact=True))
    expect(frontal).to_be_hidden()
    expect(reader.locator('[data-view="lateral"]')).to_be_visible()
    assert reader.evaluate("document.documentElement.scrollWidth === innerWidth")
    reader.get_by_role("combobox", name="Box", exact=True).select_option("model-frontal-0")
    left = reader.get_by_label("Left", exact=True)
    adjusted = str(int(float(left.input_value())) + 1)
    left.fill(adjusted)
    keyboard_submit(reader.get_by_role("button", name="Approve / add"))
    expect(overlay).to_have_attribute("x", adjusted)
    reader.get_by_label("Findings", exact=True).fill("Example entry for the coursework demo.")
    reader.get_by_label("Final impression").fill("Verification fixture.")
    reviewer_attestation = reader.get_by_role("checkbox")
    reviewer_attestation.focus()
    reviewer_attestation.press("Space")
    keyboard_submit(reader.get_by_role("button", name="Save and preview report"))
    reader.get_by_label("Your current password").fill(password)
    keyboard_submit(reader.get_by_role("button", name="Sign report"))
    expect(reader.get_by_role("heading", name="Release to case owner")).to_be_visible()
    download_url = f"{url}/cases/{case.pk}/report.pdf"
    assert owner.request.get(download_url).status == 404
    confirm = reader.get_by_role("checkbox")
    confirm.focus()
    confirm.press("Space")
    keyboard_submit(reader.get_by_role("button", name="Release report"))
    expect(reader.get_by_role("heading", name="Withdraw report")).to_be_visible()
    owner.goto(f"{url}/cases/{case.pk}/report/")
    expect(owner.get_by_text("Verification fixture.")).to_be_visible()
    assert owner.evaluate("document.documentElement.scrollWidth === innerWidth")
    with owner.expect_download() as result:
        keyboard_submit(owner.get_by_role("link", name="Download PDF"))
    assert result.value.path().read_bytes().startswith(b"%PDF")
    if screenshots:
        owner.screenshot(path=screenshots / "report-mobile.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screenshots", type=Path, help="Capture a public wrist pair from local data"
    )
    options = parser.parse_args()
    if options.screenshots:
        options.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        os.environ.update(
            DJANGO_SETTINGS_MODULE="fractureguard.web.settings",
            FG_SHARED="0",
            FG_WEB_ROOT=folder,
            FG_WEB_KEYS=str(Path(folder) / "keys"),
            FG_DELETION_DIR=str(Path(folder) / "deletions"),
            FG_ALLOWED_HOSTS="127.0.0.1",
            FG_DJANGO_KEY=secrets.token_urlsafe(48),
            FG_DATA_KEY=base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii"),
        )
        import django

        django.setup()
        from django.core.management import call_command
        from django.db import connections

        from fractureguard.web.models import User

        call_command("migrate", interactive=False, verbosity=0)
        password = secrets.token_urlsafe(22)
        User.objects.create_user(username="demo-user", password=password, role="demo")
        User.objects.create_user(username="demo-reviewer", password=password, role="reviewer")
        with socket.socket() as port_reservation:
            port_reservation.bind(("127.0.0.1", 0))
            port = port_reservation.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        service = multiprocessing.get_context("spawn").Process(target=serve_preview, args=(port,))
        service.start()
        try:
            for _ in range(40):
                try:
                    with urlopen(url, timeout=1) as response:
                        assert response.status == 200
                    break
                except URLError:
                    if not service.is_alive():
                        raise
                    time.sleep(0.25)
            else:
                raise RuntimeError("Browser test server did not start")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="msedge")
                verify(browser, url, password, options.screenshots)
                browser.close()
        finally:
            service.terminate()
            service.join(timeout=10)
            service.close()
            connections.close_all()
    print("Edge verified paired upload, focus, overlay transforms, mobile views, and PDF release.")


if __name__ == "__main__":
    main()
