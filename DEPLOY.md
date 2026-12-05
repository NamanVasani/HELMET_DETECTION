# Free online demo on Hugging Face Spaces

The Space is a small Gradio page (`space/app.py`): upload a photo or a clip of up to 20 seconds and get
helmet / no-helmet boxes. It uses the same model and thresholds as the full app, stores nothing, and runs on
the free **CPU basic** hardware (2 vCPU, 16 GB RAM). A photo takes about a second; a 20-second clip takes about a
minute on that CPU.

The full app (dashboard, cameras, review, storage) is **not** meant for a public Space: it keeps evidence of
real people and needs a login. Run that on your own machine (see README).

## Before you start (one time)

1. **Publish the weights.** The app downloads `best.pt` from the GitHub Release named in `model-manifest.json`.
   From the project folder, with the GitHub CLI signed in:

   ```bash
   gh release create model-v3 best.pt --title "Helmet model v3" \
     --notes "YOLOv8n, 5 classes. SHA-256 in model-manifest.json."
   ```

   Check the dataset licences first (both are CC BY 4.0; credit them in the release notes).
   Skip this if you prefer to upload `best.pt` into the Space instead (step 4, `--with-weights`).
2. **Create a Hugging Face account** at <https://huggingface.co/join> (free) and an access token with *write*
   permission at <https://huggingface.co/settings/tokens>.
3. Install the uploader: `pip install -U "huggingface_hub[cli]"` and sign in with `hf auth login`
   (paste the token).

## Deploy

4. Build the Space folder:

   ```bash
   .venv/bin/python scripts/build_space.py                 # weights downloaded from the release on first start
   .venv/bin/python scripts/build_space.py --with-weights  # or: include best.pt (6 MB) in the Space
   ```

   This writes `dist/space/` with `app.py`, `requirements.txt`, `README.md` (the Space settings header), the
   `helmet/` package, `thresholds.json`, `model-manifest.json` and the sample photos.
5. Create the Space in the browser: <https://huggingface.co/new-space> → name `helmet-detection` → SDK
   **Gradio** → hardware **CPU basic · free** → visibility Public → *Create Space*.
   Then upload the folder (replace `YOUR_NAME`):

   ```bash
   hf upload YOUR_NAME/helmet-detection dist/space . --repo-type space
   ```

   (No CLI? On the Space page use *Files → Add file → Upload files* and drag in everything inside `dist/space/`,
   keeping the `helmet/` and `samples/` folders.)
6. Open the Space page. The first build installs PyTorch and takes 5–10 minutes; the *Logs* tab shows progress.
   When it says *Running*, click a sample photo and **Detect**.
7. Add the Space link to the README (top line) and to the GitHub repo's *About* box.

## Updating

Re-run step 4 and the `hf upload` line. A new model needs a new release tag, a new SHA-256 in
`model-manifest.json` and a new `thresholds.json` from `scripts/evaluate_model.py`.

## If something goes wrong

| Symptom | Fix |
|---|---|
| Build log: `No matching distribution for torch==2.8.0` | Remove the `--extra-index-url` line and the torch pins from `requirements.txt`; PyPI torch also works, it is just bigger. |
| `Downloaded weights do not match model-manifest.json` | The release file is not the v3 checkpoint. Re-upload the right `best.pt`, or build with `--with-weights`. |
| `HTTP Error 404` while downloading weights | The `model-v3` release does not exist yet (step 1), or build with `--with-weights`. |
| Gradio version error | Change `sdk_version` in `space/README.md` to a current 5.x release. |
| Space sleeps | Free Spaces sleep after 48 h without visitors and wake on the next visit (about 30 s). |

## Run the Space locally

```bash
.venv/bin/pip install "gradio>=5,<6"
.venv/bin/python space/app.py      # Gradio chooses its own local port and prints the link
```
