"""Build the 23 Dec report v2 (adds plate module, both architecture diagrams, benchmarks) from report.html."""
import re, base64, cv2
R = "data/report_assets/"
s = open(R + "report.html", encoding="utf-8").read()
def img(path, w):
    im = cv2.imread(path); b = base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    return f'<img src="data:image/jpeg;base64,{b}" width="{w}">'
def rep(old, new, count=1):
    global s
    assert old in s, old[:60]
    s = s.replace(old, new, count)

rep("<h2>1. Summary</h2>", """<h2>0. In short: what it uses and how it works</h2>
<p>Everything starts with <b>one photo</b> (a camera frame or an uploaded picture). The system looks at that photo, does the steps below, and logs the result. All models are free, run on a normal PC (no graphics card) and need no internet or paid AI service.</p>
<p><b>Faces (module 1)</b></p>
<ul>
<li>YuNet: finds the face in the photo.</li>
<li>Our alignment and quality check: straightens the face and rejects blurry, dark or tiny faces.</li>
<li>SFace (main) and AuraFace (backup): turn the face into a list of numbers, a fingerprint.</li>
<li>Our own matcher: compares the fingerprint with every enrolled worker and picks the closest.</li>
<li>Our decision rules: PASS only if the match is strong and clearly ahead of the runner-up; unsure goes to a person.</li>
</ul>
<p><b>Number plates (module 2)</b></p>
<ul>
<li>YOLOv9-tiny plate detector: finds the plate in the vehicle photo.</li>
<li>RapidOCR (PaddleOCR models): reads the characters on the plate, including two-row plates.</li>
<li>Our format rules: decide the country (Zimbabwe or India) and fix look-alike mistakes (O and 0, 8 and B).</li>
<li>Our matcher: compares with the approved plates, exact or one character off.</li>
<li>Our decision rules: APPROVED only if exact, confident and unfixed; anything uncertain goes to a person.</li>
</ul>
<p>Not a model, our own code: matching, decisions, database, review queue and the browser screens.</p>

<h2>1. Summary</h2>""")
rep("<p>Date: 23 Dec 2026. Covers work done so far (started 22 Dec). Modules: (1) face attendance, (2) number plates. This report is about Module 1; Module 2 starts next.</p>",
    "<p>Date: 23 Dec 2026 (version 2, updated later in the day). Modules: (1) face attendance, (2) number plates. Both now run end to end as a prototype; this version adds the plate module, a detailed diagram of each module, and more testing.</p>")
rep("<li>Main risk: results so far use public datasets, not real gate-camera photos of the factory workers. Real photos are the next step.</li>",
    "<li>Main risk: results so far use public datasets, not real gate-camera photos of the factory workers. Real photos are the next step.</li>\n"
    "<li>NEW: the number plate module works end to end. A photo goes in; the system finds the plate, reads it, decides the country (India or Zimbabwe format) and checks it against the approved list: APPROVED, REVIEW or NOT APPROVED. Every scan is logged.</li>\n"
    "<li>Plate honesty check: on hand-checked Indian photos it reads about 10 of 15 plates correctly; it finds only about 60% of plates on Indian phone photos. Synthetic Zimbabwe plates read 56-60 of 60. There are no real Zimbabwe photos yet, so these are early numbers, not a promise.</li>")
rep("<li>43 automated tests pass. A decision log is kept in docs/PROJECT_LOG.md.</li>",
    "<li>Plate module: reader (plate finder + text reader), format and country rules (Zimbabwe, India, other), approved list with audit trail, fuzzy match (one character off goes to review), scan API with event log and review queue.</li>\n<li>Browser screens for plates: Plate scan (upload a photo, see the plate, country and decision), Approved plates (type or paste a list, try a plate), and Plate events (log plus review). Tested in the browser.</li>\n<li>81 automated tests pass. A decision log is kept in docs/PROJECT_LOG.md.</li>")

rep("<td>Face fingerprint (primary so far)</td>", "<td>Face fingerprint (backup, 512 numbers, slower)</td>")
rep("<td>Face fingerprint (backup)</td>", "<td>Face fingerprint (primary, 128 numbers, fast)</td>")
rep("approved plates (plates module to follow).", "approved plates, plate scan events and review status.")
# architecture: keep overall picture, add the two detailed ones
rep("<h2>3. Architecture</h2>", "<h2>3. Architecture</h2>\n<p><b>Overview (both modules and shared parts)</b></p>")
i = s.index("<h2>4. How it works")
s = s[:i] + ("<p>The pictures below show each module step by step, with the exact model used at each step.</p>"
  "<p><b>Module 1: Face attendance</b></p>" + img(R + "arch_face.png", 700) +
  "<p><b>Module 2: Number plates</b></p>" + img(R + "arch_plate.png", 700) + "\n\n") + s[i:]
rep("Planned: the plate pipeline and plate matching, and a React dashboard to replace the test page.", "Plate pipeline and plate matching are now built too (see below). Plate screens are now in the browser page too. Planned: a React dashboard.")
# pipeline text fix (SFace is primary now)
rep("<li>AuraFace (primary) or SFace (backup) turns the face into a list of numbers. Each worker gets 2 fingerprints per photo.</li>",
    "<li>SFace (primary, fast) turns the face into a list of 128 numbers; AuraFace (512 numbers, slower) is the backup. Each enrolled photo is stored with both fingerprints.</li>")
rep("<p>The AI models only create fingerprints. Matching, decisions and the database are our own code.</p>",
    "<p>The AI models only create fingerprints. Matching, decisions and the database are our own code.</p>\n"
    "<h3>Plate pipeline</h3><ol>\n<li>A vehicle photo comes in (shrunk to 1,600 px wide for speed).</li>\n"
    "<li>YOLOv9-tiny finds the plate boxes. If there are several plates, the biggest (nearest vehicle) is used and the others are shown to the reviewer.</li>\n"
    "<li>RapidOCR reads the text. Two-row plates are read row by row.</li>\n"
    "<li>Format rules clean the text and decide the country: Zimbabwe (3 letters + 4 digits), India (valid state code + district + series + number), otherwise OTHER/UNKNOWN. They also fix look-alike mistakes by position (O/0, 8/B, I/1).</li>\n"
    "<li>The text is compared with the approved list: exact match, or one character off.</li>\n"
    "<li>Decision: APPROVED only if exact match, confidence 80% or more, and no fixes were needed. A fixed read, low confidence or a near match goes to REVIEW. Everything else is NOT APPROVED, UNREADABLE or NO PLATE. A plate seen twice within 30 seconds is logged once.</li>\n"
    "<li>The scan is saved with the photo (plate boxed) and the plate crop. Reviewers confirm or reject.</li></ol>")
rep("</table>\n<p>Test datasets (all free, stored locally)",
    "<tr><td>YOLOv9-tiny plate detector (open-image-models)</td><td>Finds plates in a photo</td><td>Plate-specific, mAP50 about 0.9 on its own test data. Licence GPL-3.0: fine for this prototype but must be replaced with a permissive detector before it is sold.</td></tr>\n"
    "<tr><td>RapidOCR (PaddleOCR models, onnxruntime)</td><td>Reads plate text</td><td>Apache-2.0. Chosen after the plate-specific reader (fast-plate-ocr, MIT) scored 5/15 on stacked Indian plates versus 10/15.</td></tr>\n"
    "<tr><td>Format rules (our own code)</td><td>Country and fixes</td><td>Zimbabwe and Indian formats from Wikipedia; no model.</td></tr>\n"
    "</table>\n<p>Test datasets (all free, stored locally)")
rep("(5,000 photos, 500 people, CC BY 4.0, credit: Ajewole Olaitan, University of Ibadan)", "(5,000 photos, 500 people, CC BY 4.0, credit: Ajewole Olaitan, University of Ibadan), Pins and IMFDB (Indian film actors) downloaded for later")
s = s.replace("<h2>8. Conclusions</h2>", """<h3>Standard face benchmark (1,000 pairs each; are two photos the same person?)</h3>
<table border="1" cellpadding="4"><tr><th>Test</th><th>SFace</th><th>AuraFace</th></tr>
<tr><td>LFW (easy front-facing)</td><td>99.9%</td><td>99.9%</td></tr>
<tr><td>CFP-FP (front vs side profile)</td><td>97.9%</td><td>95.1%</td></tr></table>
<p>Both models are excellent on easy photos; SFace handles side-on faces better. Other benchmarks (AgeDB, CALFW, CPLFW) were not run.</p>

<h2>7b. Number plate results</h2>
<p>Datasets used (all free; real Indian plate photos with text labels are not public, and there is no public Zimbabwe set): car-plate-detection (CC0), Indian plate sets with boxes (CC0), 410 Kerala phone photos, 20,000 labelled plate crops (CC0, mixed countries), 18,000 synthetic Indian plates (CC0), plus plates we drew ourselves in the Zimbabwe format. I also hand-read 15 clear plates from the Kerala photos as ground truth.</p>
<table border="1" cellpadding="4"><tr><th>Test</th><th>Result</th><th>What it means</th></tr>
<tr><td>Finding the plate: mixed car photos (250 images, 270 plates)</td><td>87.8% found</td><td>Good on ordinary car photos. About 80 extra boxes, partly plates the dataset did not label.</td></tr>
<tr><td>Finding the plate: Indian photos (about 365 images)</td><td>57-60% found</td><td>Weak spot. Two-row scooter plates and small plates are often missed. A real gate camera, set up close, should do better; real photos will tell.</td></tr>
<tr><td>Reading the text: 15 hand-checked Kerala plates</td><td>10 of 15 exact (after rules)</td><td>Small test. The earlier reader got 5 of 15, so the change helped. Misses: blur, tilt, two plates in one photo.</td></tr>
<tr><td>Reading the text: 300 plate crops, mixed countries (plate-specific reader)</td><td>74% exact</td><td>Most errors are look-alikes (O/0, Q/1). This test was run with the earlier reader.</td></tr>
<tr><td>Zimbabwe-format plates, synthetic (60 each, OCR and rules only)</td><td>near 60/60, medium 58/60, far 56/60</td><td>Clean computer-drawn plates, so this is a best case. The 4 far misses were not read at all.</td></tr>
<tr><td>Indian format rules on 18,000 synthetic plates (36 states, 5 vehicle types)</td><td>17,808 accepted (98.9%)</td><td>The 192 rejected all use the impossible district number 00, which the generator invented. Rules recognise every valid-looking layout.</td></tr>
<tr><td>Reading 400 synthetic Indian plates</td><td>27% exact</td><td>These images are heavily faded and skewed, a stress test rather than a realistic gate photo. Yellow-on-green electric plates were the worst (0 of 76). Not a measure of real performance.</td></tr></table>
<p>Safety design (what matters most): the rules are built so a wrong read cannot open the gate on its own. In the live trials with the test photos no wrong plate was approved, but this has not yet been measured on a large set with a real approved list. A read that needed a fix, or a near-miss of an approved plate, always goes to REVIEW. Some wrong reads carry 90%+ confidence, so confidence alone is not trusted.</p>
<p>Are the models the best? Not proven. They were chosen because they are free, permissively licensed and run on a normal PC. Published comparisons disagree: the plate-specific reader beat EasyOCR in one study, while PaddleOCR wins in several others. In our own test on Indian plates, RapidOCR beat the plate-specific reader. Only real gate photos can settle it.</p>

<h2>8. Conclusions</h2>""")
rep("<li>SFace did better than AuraFace in our tests, so SFace is the better primary candidate. Proposal: SFace primary with accept 0.50, AuraFace as backup. Not yet applied; waiting for approval.</li>",
    "<li>SFace did better than AuraFace in our tests, so SFace is now the primary model with accept 0.50 and AuraFace as backup (applied after the 2,053-worker test).</li>\n<li>Plates: the reader is usable on clear, close photos. Finding small or stacked Indian plates and reading blurry plates are the weak points; the safety rules mean a wrong read does not open the gate.</li>")
rep("<li>No anti-spoofing: a held-up photo could fool the system.</li>", "<li>No anti-spoofing: a held-up photo could fool the system.</li>\n<li>Plates: no real Zimbabwe photos; Indian ground truth is only 15 hand-read plates; the plate finder is GPL-3.0 licensed (replace before selling).</li>")
i = s.index("<h2>10. Next steps"); j = s.index("</body>")
s = s[:i] + """<h2>10. Next steps</h2>
<ol>
<li>Get real gate photos (faces and plates) from Sumanta sir: they decide most of what is still uncertain.</li>
<li>Let the plate screen use the live camera as well as uploaded photos.</li>
<li>Improve plate finding on Indian two-row plates; replace the GPL detector with a permissive one before the product.</li>
<li>Re-test faces with 5 photos per worker; apply for CASIA-Face-Africa and RFW.</li>
<li>Optional: liveness (anti-photo) check; multi-face and video input.</li>
</ol>
""" + s[j:]
open(R + "report2.html", "w", encoding="utf-8").write(s); print(len(s))
