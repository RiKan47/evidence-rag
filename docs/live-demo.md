# Live demo runbook

## What visitors see

The React + TypeScript workbench calls the real FastAPI `/ask` endpoint. On entry it runs the Atlas inventory question and opens the matching source, with no typing or upload. Other sample questions run in one click. Enter, Ctrl+Enter, or Cmd+Enter submits a custom question; Shift+Enter adds a line. The public version indexes 102 documents (698 chunks): the FastAPI documentation at a pinned commit plus eight fictional Atlas, Beacon, Cedar, and Delta notes. The page states that size on arrival, and **Browse the demo corpus** lists every document with filter, paging, and a JSON download. FastAPI docs are MIT-licensed; `src/evidence_rag/static/demo/FASTAPI-LICENSE.txt` ships beside the snapshot, which `scripts/prepare_demo_corpus.py` rebuilds from the pinned revision. The demo is labeled “Passage retrieval · no LLM,” not a hosted generative model. Generated answers, exact-quote citations, and tool traces remain available with the local model setup in [the walkthrough](demo.md).

## Verify the deployment image locally

```sh
docker build --target public-demo -t evidence-rag:public-demo .
docker run --rm -p 127.0.0.1:8000:8000 evidence-rag:public-demo
```

The `public-demo` target builds the frontend, bakes in the reviewed index, and runs as an unprivileged user. It serves the UI, `/health`, and `/ask` on the same origin, with query and server concurrency limits. `/corpus` is enabled only when the index fingerprint matches the reviewed snapshot, so local or custom indexes never expose their documents. The demo disables OpenAPI, trace, search, and chunk endpoints and does not write or persist questions in the application. No uploads, keys, model weights, external inference calls, or disk volume are needed. Do not use a custom corpus or enable a model on an anonymous service. Before promoting the link, check the host's logging policy, body/rate controls and usage protection; the application limits concurrent work, not requests per IP or per day.

## Host it without changing repository visibility

Recommended first choice: a [Render Docker web service](https://render.com/docs/docker) connected to the private repository. Render imports it with the owner's approval; visitors see the website, not the GitHub repository. Apply the provided `render.yaml` from the reviewed branch. It specifies Free compute, manual deploys, port 8000, a `/health` check, and no extra services. Alternatively create a Docker Web Service manually with the root `Dockerfile`, `PORT=8000`, and Docker Command `evidence-rag serve --public-demo --index /app/index.json --host 0.0.0.0`; turn automatic deploys off so only reviewed code goes live.

[Render's free tier](https://render.com/docs/free) can spin down after 15 idle minutes and take about a minute to wake. Check the account's billing and included bandwidth/build minutes before creating the service; Free compute is not a guarantee against usage charges. Use spending controls or suspend the service at the limit. Do not use a keep-alive workaround. If cold starts are a concern, put a short recorded walkthrough on the portfolio alongside the live link rather than implying the service is always warm.

## Release checks and portfolio link

1. Open the assigned HTTPS URL from an anonymous browser. Verify the Atlas example and `atlas-storage` source appear without interaction, then run the Beacon sample in one click. Browse the full corpus, check the document/chunk counts, and download its JSON. Submit `zzqxv` with Enter and verify the no-match state. Repeat on mobile. Confirm `/runs/…` and `/docs` return 404. Test from cold as well as warm.
2. Add a **Try live demo** link to the Evidence RAG card and project detail on the Netlify portfolio. Label it “Live document search · no LLM,” and add React/TypeScript to this project’s stack. Use the actual tested HTTPS URL, not a placeholder or private GitHub link. Verify both surfaces on the deployed portfolio before sharing.
3. Keep code publication separate: review a clean export (including license, corpus attribution and benchmark provenance) and its retained history before creating a public repository. Do not flip the development archive public merely to host the demo.
