# OpenAI Plugin Submission Checklist — PyDistill Gate

Complete the steps below in order before clicking **Submit for review** in the OpenAI Developer Portal (`https://developers.openai.com/plugins/deploy/submission`).

---

## Step 1: Verify OpenAI Account & Organization Prerequisites
- [ ] Log in to the OpenAI Platform Dashboard and select the target **Organization** and **Project**.
- [ ] Confirm your role is **Owner** or has **Apps Management Write (`api.apps.write`)**.
- [ ] Complete **Individual or Business Identity Verification** in Organization Settings.
- [ ] **IMPORTANT**: Update `author.name` and `extensions["com.openai"].interface.developerName` in [`plugin.json`](../plugin.json) so `developerName` **matches your verified legal/business name** on OpenAI (otherwise review will reject it).

## Step 2: Publish Repository & Enable GitHub Pages (HTTPS URLs)
OpenAI checks that `websiteURL`, `supportURL`, `privacyPolicyURL`, and `termsOfServiceURL` return live HTTPS responses:
- [ ] Create GitHub repo `Andrea010725/pydistill-gate` (public) and push this directory.
- [ ] In GitHub repo **Settings -> Pages**, set Source to **Deploy from a branch**, Branch `main`, folder `/docs`, and Save.
- [ ] Verify these three HTTPS URLs load cleanly in a browser (HTTP 200):
  - `https://andrea010725.github.io/pydistill-gate/`
  - `https://andrea010725.github.io/pydistill-gate/privacy.html`
  - `https://andrea010725.github.io/pydistill-gate/terms.html`
- [ ] Verify `https://github.com/Andrea010725/pydistill-gate/issues` is accessible.

## Step 3: Validate & Build the Clean Plugin ZIP
Run the automated compliance validator + unit tests + ZIP builder from the project root:
```bash
python3 -m unittest discover -s tests -v
python3 submission/build_and_validate.py
```
Confirm:
- [ ] All unit tests pass.
- [ ] `build_and_validate.py` reports **0 errors, 0 warnings** and writes `dist/pydistill-gate-1.0.0.zip`.

## Step 4: Upload & Submit in OpenAI Developer Portal
- [ ] Open **Plugins** in the OpenAI Platform Dashboard.
- [ ] Click **Upload new or existing plugin** / **Create plugin** and choose **Skills only** (do **not** attach an MCP server).
- [ ] Select your verified developer identity.
- [ ] Upload `dist/pydistill-gate-1.0.0.zip`.
- [ ] Inspect the **Metadata & Skills** automated scan results; resolve any findings if flagged and re-upload a fresh ZIP.
- [ ] Copy the positive & negative test cases and security summary from [`submission/REVIEW_GUIDE.md`](REVIEW_GUIDE.md) into the reviewer notes.
- [ ] Click **Submit for review**.
- [ ] Once approved, choose when to click **Publish** to make PyDistill Gate live in the ChatGPT & Codex Plugin Directory.
